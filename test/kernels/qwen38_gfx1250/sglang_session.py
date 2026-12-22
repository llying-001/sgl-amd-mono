# SPDX-License-Identifier: Apache-2.0
"""SGLang itself, in this process, serving a tiny checkpoint with the ``agentic``
flags of ``launch_sgl_server.sh``: the real ``Scheduler`` (its ``TpModelWorker``,
``EAGLEWorkerV2`` draft worker, memory pools, attention backends and, unless
``eager``, its CUDA graphs), with this process in the place of the tokenizer and
detokenizer processes.

Nothing of SGLang is imitated: the model is what SGLang's loader and its gfx1250
load-time transforms make of the checkpoint, the pools are what SGLang allocates,
and every verify / draft extend / draft decode forward is the one SGLang's worker
builds for the requests submitted here. ``Session.on_forward`` observes every
``ModelRunner.forward`` (target and draft) with the pools before and after it.

One session a process (SGLang's runtime context is published once).
"""

from __future__ import annotations

import os
import time
from array import array
from typing import Callable, Optional

import torch

# the flags of launch_sgl_server.sh (PROFILE=agentic), minus the HTTP server's
AGENTIC_ENV = {
    "SGLANG_USE_AITER": "1",
    "SGLANG_AITER_HONOR_EXPLICIT_MEM_FRACTION": "1",
    "AITER_GDR_FLYDSL": "1",
    "SGLANG_ENABLE_SPEC_V2": "1",
}


def agentic_argv(model_path: str, conc: int) -> list:
    return [
        "--model-path", model_path,
        "--trust-remote-code",
        "--tp-size", "1",
        "--quantization", "quark",
        "--attention-backend", "aiter",
        "--page-size", "64",
        "--mamba-ssm-dtype", "bfloat16",
        "--json-model-override-args",
        '{"text_config": {"ple_embedding_dtype": "float8_e4m3fn"}}',
        "--speculative-algorithm", "NEXTN",
        "--speculative-num-steps", "3",
        "--speculative-eagle-topk", "1",
        "--speculative-num-draft-tokens", "4",
        "--chunked-prefill-size", "16384",
        "--watchdog-timeout", "1200",
        "--kv-cache-dtype", "auto",
        "--mem-fraction-static", "0.9",
        "--max-running-requests", str(conc),
        "--cuda-graph-max-bs-decode", str(conc),
    ]  # fmt: skip


class Session:
    """SGLang's scheduler on ``ckpt_dir``.

    ``conc``: ``--max-running-requests`` / ``--cuda-graph-max-bs-decode`` (the
    launcher's CONC). ``eager``: no decode CUDA graphs, so every forward is a
    Python call that hooks can look into. ``max_total_tokens`` and
    ``max_mamba_cache_size`` bound the KV and GDN state pools (the launcher lets
    SGLang fill 90 % of the GPU, which a test must not).

    ``mono_pools``: allocate the pools as ``--enable-amd-monokernel`` makes
    SGLang allocate them. The flag has one effect on the stock path of this
    model (``KVCacheConfigurator._linear_lossless_verify_enabled``): the GDN
    target verify keeps a BF16 snapshot of the SSM state per draft token
    (``intermediate_ssm``), which the launches write, instead of the lossless
    (u, k, g) tuple ring our SGLang otherwise verifies with on gfx1250. The
    flag itself cannot be passed here: it would install the launches.
    ``simulate_acc_len``: the launcher's ``SGLANG_SIMULATE_ACC_LEN`` (agentic:
    2.32); ``None`` for real acceptance.
    """

    def __init__(
        self,
        ckpt_dir: str,
        *,
        conc: int = 2,
        eager: bool = True,
        max_total_tokens: int = 131072,
        max_mamba_cache_size: int = 32,
        mono_pools: bool = True,
        simulate_acc_len: Optional[float] = 2.32,
        extra_args: tuple = (),
        extra_env: Optional[dict] = None,
        log_level: str = "warning",
    ):
        env = dict(AGENTIC_ENV)
        if simulate_acc_len is not None:
            env["SGLANG_SIMULATE_ACC_LEN"] = str(simulate_acc_len)
        env.update(extra_env or {})
        os.environ.update(env)
        argv = agentic_argv(ckpt_dir, conc)
        argv += ["--max-total-tokens", str(max_total_tokens), "--log-level", log_level]
        argv += ["--max-mamba-cache-size", str(max_mamba_cache_size)]
        if eager:
            argv += ["--disable-decode-cuda-graph"]
        argv += list(extra_args)
        self.argv, self.env, self.eager, self.conc = argv, env, eager, conc

        from sglang.srt.entrypoints.engine import _set_envs_and_config
        from sglang.srt.managers.scheduler import Scheduler
        from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator
        from sglang.srt.plugins import load_plugins
        from sglang.srt.runtime_context import SpawnRanks, publish, spawn_world_rank
        from sglang.srt.server_args import PortArgs, prepare_server_args
        from sglang.srt.utils import configure_logger

        tic = time.time()
        if mono_pools:
            KVCacheConfigurator._linear_lossless_verify_enabled = lambda self: False
        load_plugins()
        sa = prepare_server_args(argv)
        configure_logger(sa)
        sa.resolve_once()
        _set_envs_and_config(sa)
        sa.check_server_args()
        self.server_args = sa
        self.port_args = PortArgs.init_new(sa)
        publish(
            sa,
            role="scheduler",
            ranks=SpawnRanks(
                world_rank=spawn_world_rank(sa, tp_rank=0, pp_rank=0),
                dp_rank=None,
                gpu_id=0,
            ),
        )
        self.scheduler = s = Scheduler(sa, self.port_args)
        self.boot_seconds = time.time() - tic
        # this process is the tokenizer and the detokenizer: requests come from
        # ``submit``, outputs are kept in ``outputs``
        self._pending: list = []
        self.outputs: list = []
        type(s.request_receiver)._pull_raw_reqs = lambda receiver: self._pull()
        for name in ("send_to_detokenizer", "send_to_tokenizer"):
            getattr(s.ipc_channels, name).send_output = self._collect
        self._iter_hook: Optional[Callable] = None
        inc = s.increment_scheduler_iterations

        def on_iteration():
            inc()
            if self._iter_hook is not None and self._iter_hook():
                s.gracefully_exit = True

        s.increment_scheduler_iterations = on_iteration
        self._loop_started = False
        self._rid = 0

    # ------------------------------------------------------------ the models
    @property
    def target_runner(self):
        return self.scheduler.tp_worker.model_runner

    @property
    def draft_worker(self):
        """SGLang's ``EagleDraftWorker``."""
        return self.scheduler.draft_worker.draft_worker

    @property
    def draft_runner(self):
        return self.draft_worker.draft_runner

    @property
    def target_model(self):
        return self.target_runner.model

    @property
    def draft_model(self):
        return self.draft_runner.model

    # ------------------------------------------------------------ requests
    def _pull(self):
        reqs, self._pending = self._pending, []
        return reqs

    def _collect(self, *args, **kwargs):
        self.outputs.append(args[0] if args else kwargs)

    def submit(self, input_ids, max_new_tokens: int, rid: Optional[str] = None) -> str:
        """Queue a generation request of token ids, as the tokenizer manager
        sends one (greedy sampling)."""
        from sglang.srt.managers.io_struct import TokenizedGenerateReqInput
        from sglang.srt.sampling.sampling_params import SamplingParams

        if rid is None:
            rid, self._rid = f"fixture-{self._rid}", self._rid + 1
        sp = SamplingParams(temperature=0.0, max_new_tokens=max_new_tokens)
        sp.normalize(None)
        req = TokenizedGenerateReqInput(
            rid=rid,
            input_text="",
            input_ids=array("q", [int(t) for t in input_ids]),
            input_embeds=None,
            mm_inputs=None,
            token_type_ids=None,
            sampling_params=sp,
            return_logprob=False,
            logprob_start_len=-1,
            top_logprobs_num=0,
            token_ids_logprob=None,
            stream=False,
        )
        self._pending.append(req)
        return rid

    def idle(self) -> bool:
        """No request queued here or anywhere in the scheduler."""
        return not self._pending and bool(self.scheduler.is_fully_idle())

    def drain(self, max_seconds: float = 600.0) -> None:
        """Run the scheduler until every submitted request has finished (the next
        batch then holds only the next requests)."""
        self.run(self.idle, max_seconds)

    def run(self, stop: Callable[[], bool], max_seconds: float = 600.0) -> None:
        """Run SGLang's scheduler loop until ``stop()`` is true at the start of
        an iteration (checked once an iteration)."""
        from sglang.srt.managers.scheduler import dispatch_event_loop

        s = self.scheduler
        deadline = time.time() + max_seconds

        def hook():
            if time.time() > deadline:
                raise TimeoutError("the scheduler loop ran past its time limit")
            return stop()

        self._iter_hook = hook
        s.gracefully_exit = False
        try:
            if not self._loop_started:
                # the first entry: the scheduler's own loop set-up
                self._loop_started = True
                s.run_event_loop()
            else:
                with s.device_module.StreamContext(s.schedule_stream):
                    dispatch_event_loop(s)
        finally:
            self._iter_hook = None
            torch.cuda.synchronize()
