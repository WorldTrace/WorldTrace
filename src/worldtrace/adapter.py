"""Plug-and-play adapter protocol and rollout utilities for world models."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, TypeAlias, runtime_checkable

import numpy as np
import torch

Obs: TypeAlias = torch.Tensor | Mapping[str, torch.Tensor | None]
Action: TypeAlias = torch.Tensor | None


@runtime_checkable
class WorldModelAdapter(Protocol):
    """Minimal protocol for adapting any PyTorch world model or JEPA to WorldTrace."""

    def encode(self, obs: Obs, state: Any = None) -> Any:
        """Encode observation(s) into a latent tensor `z` or `(z, next_state)`."""
        ...

    def step(
        self,
        z: torch.Tensor,
        action: Action = None,
        state: Any = None,
    ) -> Any:
        """Predict next latent `z_next` or `(z_next, next_state)`."""
        ...

    def probe(self, z: torch.Tensor) -> torch.Tensor:
        """Map latent `z` to interpretable physical or task readouts."""
        ...


@dataclass
class RolloutResult:
    """Structured output of a world-model rollout."""

    latents: torch.Tensor
    probes: torch.Tensor | None
    states: list[Any] | None
    timestamps: np.ndarray
    encoded_mask: np.ndarray

    @property
    def horizon(self) -> int:
        return int(self.latents.shape[0])

    def summary(self) -> dict[str, Any]:
        """Return a JSON-serializable summary of rollout shapes, device, and modes."""
        return {
            "horizon": self.horizon,
            "latents_shape": list(self.latents.shape),
            "latents_dtype": str(self.latents.dtype),
            "device": str(self.latents.device),
            "probes_shape": None if self.probes is None else list(self.probes.shape),
            "has_states": self.states is not None,
            "n_encoded_steps": int(np.sum(self.encoded_mask)),
        }


def _accepts_arg(fn: Callable[..., Any], name: str, min_positional: int) -> bool:
    """Inspect a callable once to check if it accepts a named or positional arg."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False

    pos_count = 0
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
        if param.kind == inspect.Parameter.VAR_POSITIONAL:
            return True
        if param.name == name:
            return True
        if param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            pos_count += 1
    return pos_count >= min_positional


def _unpack_latent_state(output: Any, prev_state: Any) -> tuple[torch.Tensor, Any]:
    """Normalize `z` or `(z, next_state)` outputs into a `(z, state)` tuple."""
    if isinstance(output, tuple) and len(output) == 2 and isinstance(output[0], torch.Tensor):
        return output[0], output[1]
    if isinstance(output, torch.Tensor):
        return output, prev_state
    raise TypeError(
        f"Expected world model method to return a Tensor or (Tensor, state), got {type(output).__name__}."
    )


def _seq_len(obs_seq: Any) -> int:
    if isinstance(obs_seq, torch.Tensor):
        return int(obs_seq.shape[0])
    if isinstance(obs_seq, Mapping):
        for val in obs_seq.values():
            if val is not None:
                return int(val.shape[0])
        raise ValueError("Observation mapping contains only None values.")
    if isinstance(obs_seq, Sequence):
        return len(obs_seq)
    raise TypeError(f"Unsupported obs_seq type: {type(obs_seq).__name__}")


def _get_obs_at(obs_seq: Any, idx: int) -> Obs:
    if isinstance(obs_seq, torch.Tensor):
        return obs_seq[idx]
    if isinstance(obs_seq, Mapping):
        return {k: (None if v is None else v[idx]) for k, v in obs_seq.items()}
    return obs_seq[idx]


def _get_action_at(actions: Any, idx: int) -> Action:
    if actions is None:
        return None
    if isinstance(actions, torch.Tensor):
        return actions[idx]
    return actions[idx]


def _infer_obs_device_and_batch(obs: Obs) -> tuple[torch.device | None, int]:
    tensor: torch.Tensor | None = None
    if isinstance(obs, torch.Tensor):
        tensor = obs
    elif isinstance(obs, Mapping):
        for v in obs.values():
            if isinstance(v, torch.Tensor):
                tensor = v
                break
    if tensor is None:
        return None, 1
    batch_size = 1 if tensor.ndim <= 1 else int(tensor.shape[0])
    return tensor.device, batch_size


class _AdapterWrapper:
    """Signature-adapting wrapper around arbitrary world model objects.

    Inspects method signatures once on construction so legacy stateless 2- or
    3-method objects (`encode(obs)`, `step(z, action)`, optional `probe(z)`)
    work unmodified alongside stateful recurrent models and optional helpers
    (`init_state`, `encode_state`, `plan`).
    """

    def __init__(
        self,
        model: Any,
        *,
        is_differentiable: bool | None = None,
    ) -> None:
        if not callable(getattr(model, "encode", None)):
            raise TypeError("Model must define a callable `encode` method.")
        if not callable(getattr(model, "step", None)):
            raise TypeError("Model must define a callable `step` method.")

        self.model = model
        self._encode_fn = model.encode
        self._step_fn = model.step

        self._encode_takes_state = _accepts_arg(self._encode_fn, "state", 2)
        self._step_takes_action = _accepts_arg(self._step_fn, "action", 2)
        self._step_takes_state = _accepts_arg(self._step_fn, "state", 3)

        # Support models (such as CallableAdapter) that expose explicit capability flags.
        probe_attr = getattr(model, "probe", None)
        self._has_probe = bool(
            getattr(model, "has_probe", callable(probe_attr))
        ) and callable(probe_attr)
        self._probe_fn = probe_attr if self._has_probe else None

        init_state_attr = getattr(model, "init_state", None)
        self._has_init_state = bool(
            getattr(model, "has_init_state", callable(init_state_attr))
        ) and callable(init_state_attr)
        self._init_state_fn = init_state_attr if self._has_init_state else None
        self._init_state_takes_device = (
            _accepts_arg(self._init_state_fn, "device", 2)
            if self._init_state_fn is not None
            else False
        )

        encode_state_attr = getattr(model, "encode_state", None)
        self._has_encode_state = bool(
            getattr(model, "has_encode_state", callable(encode_state_attr))
        ) and callable(encode_state_attr)
        self._encode_state_fn = encode_state_attr if self._has_encode_state else None

        plan_attr = getattr(model, "plan", None)
        self._has_plan = bool(
            getattr(model, "has_plan", callable(plan_attr))
        ) and callable(plan_attr)
        self._plan_fn = plan_attr if self._has_plan else None
        self._plan_takes_goal = (
            _accepts_arg(self._plan_fn, "goal", 2)
            if self._plan_fn is not None
            else False
        )

        if is_differentiable is None:
            self.is_differentiable: bool = bool(getattr(model, "is_differentiable", True))
        else:
            self.is_differentiable = bool(is_differentiable)

    @property
    def has_probe(self) -> bool:
        return self._has_probe

    @property
    def has_init_state(self) -> bool:
        return self._has_init_state

    @property
    def has_encode_state(self) -> bool:
        return self._has_encode_state

    @property
    def has_plan(self) -> bool:
        return self._has_plan

    def describe(self) -> dict[str, Any]:
        """Return a JSON-serializable capability summary for inspection and AI agents."""
        return {
            "model_type": type(self.model).__name__,
            "is_differentiable": self.is_differentiable,
            "has_probe": self._has_probe,
            "has_init_state": self._has_init_state,
            "has_encode_state": self._has_encode_state,
            "has_plan": self._has_plan,
            "encode_takes_state": self._encode_takes_state,
            "step_takes_action": self._step_takes_action,
            "step_takes_state": self._step_takes_state,
        }

    def init_state(
        self,
        batch_size: int = 1,
        device: torch.device | str | None = None,
    ) -> Any:
        if not self._has_init_state or self._init_state_fn is None:
            return None
        if self._init_state_takes_device:
            return self._init_state_fn(batch_size, device=device)
        return self._init_state_fn(batch_size)

    def encode(self, obs: Obs, state: Any = None) -> Any:
        if self._encode_takes_state:
            return self._encode_fn(obs, state)
        return self._encode_fn(obs)

    def encode_with_state(self, obs: Obs, state: Any = None) -> tuple[torch.Tensor, Any]:
        out = self.encode(obs, state=state)
        return _unpack_latent_state(out, state)

    def step(
        self,
        z: torch.Tensor,
        action: Action = None,
        state: Any = None,
    ) -> Any:
        if self._step_takes_state:
            return self._step_fn(z, action, state)
        if self._step_takes_action:
            return self._step_fn(z, action)
        return self._step_fn(z)

    def step_with_state(
        self,
        z: torch.Tensor,
        action: Action = None,
        state: Any = None,
    ) -> tuple[torch.Tensor, Any]:
        out = self.step(z, action=action, state=state)
        return _unpack_latent_state(out, state)

    def probe(self, z: torch.Tensor) -> torch.Tensor:
        if not self._has_probe or self._probe_fn is None:
            raise NotImplementedError(
                f"{type(self.model).__name__} does not implement `probe(z)`."
            )
        return self._probe_fn(z)

    def encode_state(self, s: torch.Tensor) -> torch.Tensor:
        if not self._has_encode_state or self._encode_state_fn is None:
            raise NotImplementedError(
                f"{type(self.model).__name__} does not implement `encode_state(s)`."
            )
        return self._encode_state_fn(s)

    def plan(self, z: torch.Tensor, goal: torch.Tensor | None = None) -> torch.Tensor:
        if not self._has_plan or self._plan_fn is None:
            raise NotImplementedError(
                f"{type(self.model).__name__} does not implement `plan(z, goal=None)`."
            )
        if self._plan_takes_goal:
            return self._plan_fn(z, goal=goal)
        return self._plan_fn(z)

    def rollout(
        self,
        obs_seq: torch.Tensor | Sequence[Obs] | Mapping[str, torch.Tensor | None],
        actions: torch.Tensor | Sequence[Action] | None = None,
        *,
        reset_every: int | None = None,
        outage_mask: Sequence[bool] | np.ndarray | torch.Tensor | None = None,
        init_state: Any = None,
        z0: torch.Tensor | None = None,
        run_probe: bool = True,
        timestamps: Sequence[float] | np.ndarray | None = None,
        batch_size: int | None = None,
    ) -> RolloutResult:
        """Roll out latents (and optional probes/states) over an observation sequence.

        Mode semantics:
        - `reset_every=None` and `outage_mask=None`: open-loop rollout (`encode` at
          `t=0`, `step` for `t=1..T-1`).
        - `reset_every=k` (`k >= 1`): re-encode when `t % k == 0` unless masked by
          `outage_mask`.
        - `outage_mask` provided with `reset_every=None`: encode whenever
          `not outage_mask[t]`, and step open-loop whenever `outage_mask[t]` is True.
        """
        T = _seq_len(obs_seq)
        if T == 0:
            raise ValueError("`obs_seq` must contain at least one timestep.")
        if reset_every is not None and reset_every < 1:
            raise ValueError(f"`reset_every` must be >= 1, got {reset_every}.")

        mask_arr: np.ndarray | None = None
        if outage_mask is not None:
            if isinstance(outage_mask, torch.Tensor):
                mask_arr = outage_mask.detach().cpu().numpy().astype(bool)
            else:
                mask_arr = np.asarray(outage_mask, dtype=bool)
            if mask_arr.shape[0] != T:
                raise ValueError(
                    f"`outage_mask` length ({mask_arr.shape[0]}) must match `obs_seq` length ({T})."
                )

        if timestamps is None:
            ts_arr = np.arange(T, dtype=np.float64)
        else:
            ts_arr = np.asarray(timestamps, dtype=np.float64)
            if ts_arr.shape[0] != T:
                raise ValueError(
                    f"`timestamps` length ({ts_arr.shape[0]}) must match `obs_seq` length ({T})."
                )

        obs0 = _get_obs_at(obs_seq, 0)
        device, inferred_batch = _infer_obs_device_and_batch(obs0)
        eff_batch = inferred_batch if batch_size is None else int(batch_size)

        state = init_state
        if state is None and self._has_init_state:
            state = self.init_state(eff_batch, device=device)

        latents: list[torch.Tensor] = []
        probes: list[torch.Tensor] = []
        states: list[Any] = []
        encoded_mask = np.zeros(T, dtype=bool)
        do_probe = bool(run_probe and self._has_probe)

        for t in range(T):
            is_outage = bool(mask_arr[t]) if mask_arr is not None else False
            if t == 0:
                if is_outage:
                    if z0 is None:
                        raise ValueError("Cannot mask observation at t=0 without providing `z0`.")
                    z = z0
                else:
                    z, state = self.encode_with_state(obs0, state=state)
                    encoded_mask[0] = True
            else:
                if is_outage:
                    should_encode = False
                elif reset_every is not None:
                    should_encode = (t % reset_every) == 0
                elif mask_arr is not None:
                    should_encode = True
                else:
                    should_encode = False

                if should_encode:
                    obs_t = _get_obs_at(obs_seq, t)
                    z, state = self.encode_with_state(obs_t, state=state)
                    encoded_mask[t] = True
                else:
                    act_prev = _get_action_at(actions, t - 1)
                    z, state = self.step_with_state(z, action=act_prev, state=state)

            latents.append(z)
            states.append(state)
            if do_probe:
                probes.append(self.probe(z))

        latents_tensor = torch.stack(latents, dim=0)
        probes_tensor = torch.stack(probes, dim=0) if do_probe else None
        states_out = states if any(s is not None for s in states) else None
        return RolloutResult(
            latents=latents_tensor,
            probes=probes_tensor,
            states=states_out,
            timestamps=ts_arr,
            encoded_mask=encoded_mask,
        )


def wrap_adapter(
    model: Any,
    *,
    is_differentiable: bool | None = None,
) -> _AdapterWrapper:
    """Wrap a user model into a normalized WorldTrace `_AdapterWrapper`."""
    if isinstance(model, _AdapterWrapper):
        if is_differentiable is not None and model.is_differentiable != bool(is_differentiable):
            return _AdapterWrapper(model.model, is_differentiable=is_differentiable)
        return model
    return _AdapterWrapper(model, is_differentiable=is_differentiable)


def describe_adapter(model: Any) -> dict[str, Any]:
    """Wrap (if needed) and return a JSON-serializable adapter capability dictionary."""
    return wrap_adapter(model).describe()


def _zero_like_obs(obs: Obs) -> Obs:
    if isinstance(obs, torch.Tensor):
        return torch.zeros_like(obs)
    return {k: (None if v is None else torch.zeros_like(v)) for k, v in obs.items()}


def _stack_obs_window(window: Sequence[Obs], time_axis: int | None) -> Obs:
    first = window[0]
    if isinstance(first, torch.Tensor):
        tensors = [w for w in window if isinstance(w, torch.Tensor)]
        axis = (0 if first.ndim <= 1 else 1) if time_axis is None else time_axis
        return torch.stack(tensors, dim=axis)

    stacked: dict[str, torch.Tensor | None] = {}
    for key in first.keys():
        vals: list[torch.Tensor | None] = []
        for w in window:
            if not isinstance(w, Mapping):
                raise TypeError("Mixed Tensor and Mapping observations inside WindowedAdapter window.")
            vals.append(w[key])
        if all(v is None for v in vals):
            stacked[key] = None
        else:
            ref = next(v for v in vals if v is not None)
            filled = [torch.zeros_like(ref) if v is None else v for v in vals]
            axis = (0 if ref.ndim <= 1 else 1) if time_axis is None else time_axis
            stacked[key] = torch.stack(filled, dim=axis)
    return stacked


class WindowedAdapter:
    """History-conditioned / block-causal adapter passing the last `H` observations.

    Maintains a purely functional rolling window in `state`, so parallel
    counterfactual rollouts never mutate shared history buffers.
    """

    def __init__(
        self,
        model: Any,
        window_size: int,
        *,
        pad_mode: str = "repeat",
        time_axis: int | None = None,
        step_uses_action_window: bool = False,
    ) -> None:
        if window_size < 1:
            raise ValueError(f"`window_size` must be >= 1, got {window_size}.")
        if pad_mode not in ("repeat", "zero"):
            raise ValueError(f"`pad_mode` must be 'repeat' or 'zero', got {pad_mode!r}.")

        self._inner = wrap_adapter(model)
        self.window_size = int(window_size)
        self.pad_mode = pad_mode
        self.time_axis = time_axis
        self.step_uses_action_window = bool(step_uses_action_window)
        self.is_differentiable = self._inner.is_differentiable

    @property
    def has_probe(self) -> bool:
        return self._inner.has_probe

    @property
    def has_init_state(self) -> bool:
        return True

    @property
    def has_encode_state(self) -> bool:
        return self._inner.has_encode_state

    @property
    def has_plan(self) -> bool:
        return self._inner.has_plan

    def init_state(
        self,
        batch_size: int = 1,
        device: torch.device | str | None = None,
    ) -> dict[str, Any]:
        inner_state = (
            self._inner.init_state(batch_size, device=device)
            if self._inner.has_init_state
            else None
        )
        return {
            "obs_hist": (),
            "act_hist": (),
            "inner_state": inner_state,
        }

    def encode(self, obs: Obs, state: Any = None) -> tuple[torch.Tensor, dict[str, Any]]:
        if state is None:
            obs_hist: tuple[Obs, ...] = ()
            act_hist: tuple[Action, ...] = ()
            inner_state = None
        else:
            obs_hist = tuple(state.get("obs_hist", ()))
            act_hist = tuple(state.get("act_hist", ()))
            inner_state = state.get("inner_state", None)

        new_hist = (obs_hist + (obs,))[-self.window_size :]
        if len(new_hist) < self.window_size:
            pad_item = new_hist[0] if self.pad_mode == "repeat" else _zero_like_obs(obs)
            pad_count = self.window_size - len(new_hist)
            padded = (pad_item,) * pad_count + new_hist
        else:
            padded = new_hist

        obs_window = _stack_obs_window(padded, self.time_axis)
        z, next_inner = self._inner.encode_with_state(obs_window, state=inner_state)
        next_state = {
            "obs_hist": new_hist,
            "act_hist": act_hist,
            "inner_state": next_inner,
        }
        return z, next_state

    def step(
        self,
        z: torch.Tensor,
        action: Action = None,
        state: Any = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        if state is None:
            obs_hist: tuple[Obs, ...] = ()
            act_hist: tuple[Action, ...] = ()
            inner_state = None
        else:
            obs_hist = tuple(state.get("obs_hist", ()))
            act_hist = tuple(state.get("act_hist", ()))
            inner_state = state.get("inner_state", None)

        new_act_hist = (act_hist + (action,))[-self.window_size :]
        step_action: Any = action
        if self.step_uses_action_window and action is not None:
            if len(new_act_hist) < self.window_size:
                pad_a = action if self.pad_mode == "repeat" else torch.zeros_like(action)
                padded_a = (pad_a,) * (self.window_size - len(new_act_hist)) + new_act_hist
            else:
                padded_a = new_act_hist
            filled_a = [torch.zeros_like(action) if a is None else a for a in padded_a]
            axis = (0 if action.ndim <= 1 else 1) if self.time_axis is None else self.time_axis
            step_action = torch.stack(filled_a, dim=axis)

        z_next, next_inner = self._inner.step_with_state(z, action=step_action, state=inner_state)
        next_state = {
            "obs_hist": obs_hist,
            "act_hist": new_act_hist,
            "inner_state": next_inner,
        }
        return z_next, next_state

    def probe(self, z: torch.Tensor) -> torch.Tensor:
        return self._inner.probe(z)

    def encode_state(self, s: torch.Tensor) -> torch.Tensor:
        return self._inner.encode_state(s)

    def plan(self, z: torch.Tensor, goal: torch.Tensor | None = None) -> torch.Tensor:
        return self._inner.plan(z, goal=goal)


class CallableAdapter:
    """Function-based world model adapter for quick wrapping."""

    def __init__(
        self,
        encode_fn: Callable[..., Any],
        step_fn: Callable[..., Any],
        probe_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        *,
        init_state_fn: Callable[..., Any] | None = None,
        encode_state_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        plan_fn: Callable[..., torch.Tensor] | None = None,
        is_differentiable: bool = True,
    ) -> None:
        self._encode_fn = encode_fn
        self._step_fn = step_fn
        self._probe_fn = probe_fn
        self._init_state_fn = init_state_fn
        self._encode_state_fn = encode_state_fn
        self._plan_fn = plan_fn
        self.is_differentiable = bool(is_differentiable)

        self._encode_takes_state = _accepts_arg(encode_fn, "state", 2)
        self._step_takes_action = _accepts_arg(step_fn, "action", 2)
        self._step_takes_state = _accepts_arg(step_fn, "state", 3)
        self._init_state_takes_device = (
            _accepts_arg(init_state_fn, "device", 2)
            if init_state_fn is not None
            else False
        )
        self._plan_takes_goal = (
            _accepts_arg(plan_fn, "goal", 2)
            if plan_fn is not None
            else False
        )

    @property
    def has_probe(self) -> bool:
        return self._probe_fn is not None

    @property
    def has_init_state(self) -> bool:
        return self._init_state_fn is not None

    @property
    def has_encode_state(self) -> bool:
        return self._encode_state_fn is not None

    @property
    def has_plan(self) -> bool:
        return self._plan_fn is not None

    def init_state(
        self,
        batch_size: int = 1,
        device: torch.device | str | None = None,
    ) -> Any:
        if self._init_state_fn is None:
            return None
        if self._init_state_takes_device:
            return self._init_state_fn(batch_size, device=device)
        return self._init_state_fn(batch_size)

    def encode(self, obs: Obs, state: Any = None) -> Any:
        if self._encode_takes_state:
            return self._encode_fn(obs, state)
        return self._encode_fn(obs)

    def step(
        self,
        z: torch.Tensor,
        action: Action = None,
        state: Any = None,
    ) -> Any:
        if self._step_takes_state:
            return self._step_fn(z, action, state)
        if self._step_takes_action:
            return self._step_fn(z, action)
        return self._step_fn(z)

    def probe(self, z: torch.Tensor) -> torch.Tensor:
        if self._probe_fn is None:
            raise NotImplementedError("CallableAdapter was initialized without `probe_fn`.")
        return self._probe_fn(z)

    def encode_state(self, s: torch.Tensor) -> torch.Tensor:
        if self._encode_state_fn is None:
            raise NotImplementedError("CallableAdapter was initialized without `encode_state_fn`.")
        return self._encode_state_fn(s)

    def plan(self, z: torch.Tensor, goal: torch.Tensor | None = None) -> torch.Tensor:
        if self._plan_fn is None:
            raise NotImplementedError("CallableAdapter was initialized without `plan_fn`.")
        if self._plan_takes_goal:
            return self._plan_fn(z, goal=goal)
        return self._plan_fn(z)
