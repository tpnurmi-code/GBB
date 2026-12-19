"""Closed-form continuous-time population dynamics."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from gbb.config import config


class CfCLayer(nn.Module):
    """Node-wise continuous-time dynamics with interpretable time constants."""

    def __init__(self, input_size: int, hidden_size: int, num_nodes: int) -> None:
        super().__init__()
        if input_size <= 0 or hidden_size <= 0 or num_nodes <= 0:
            raise ValueError("input_size, hidden_size, and num_nodes must be positive")

        self.input_size = int(input_size)
        self.hidden_size = int(hidden_size)
        self.num_nodes = int(num_nodes)
        self.input_projection: nn.Module = (
            nn.Identity()
            if input_size == hidden_size
            else nn.Linear(input_size, hidden_size)
        )
        combined_size = hidden_size * 2
        self.f_neural = nn.Sequential(
            nn.Linear(combined_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
        )
        self.g_gate = nn.Sequential(
            nn.Linear(combined_size, hidden_size),
            nn.Sigmoid(),
        )

        # Mechanistic gate policy.
        #
        # In fixed-gate mode, persistence is controlled only by tau:
        #
        #   h_new = exp(-dt/tau) * h_prev
        #           + (1-exp(-dt/tau)) * candidate
        #
        # The learned gate module is retained in the state dict for
        # backward compatibility with older learned-gate checkpoints,
        # but its parameters are frozen and ignored.
        self.fix_gate_to_one = bool(
            config.CFC_FIX_GATE_TO_ONE
        )

        if self.fix_gate_to_one:
            for parameter in self.g_gate.parameters():
                parameter.requires_grad_(False)

        self.tau_system = nn.Linear(hidden_size, 1)
        self.drive_head = nn.Linear(hidden_size, 1)
        self.node_bias = nn.Parameter(torch.randn(num_nodes, hidden_size) * 0.1)

        # Diagnostic mechanistic controls.
        self.fix_tau_to_constant = bool(
            config.CFC_FIX_TAU_TO_CONSTANT
        )

        self.fixed_tau_value = float(
            config.CFC_FIXED_TAU_VALUE
        )

        self.use_explicit_node_tau = bool(
            config.CFC_USE_EXPLICIT_NODE_TAU
        )

        self.explicit_node_tau_init = float(
            config.CFC_EXPLICIT_NODE_TAU_INIT
        )

        if (self.fix_tau_to_constant and self.use_explicit_node_tau):
            raise ValueError(
                "fix_tau_to_constant and "
                "use_explicit_node_tau are mutually exclusive."
        )

        self.disable_node_bias = bool(
            config.CFC_DISABLE_NODE_BIAS
        )

        self.use_explicit_node_drive = bool(
            config.CFC_USE_EXPLICIT_NODE_DRIVE
        )

        self.fix_intrinsic_drive_to_constant = bool(
            config.CFC_FIX_INTRINSIC_DRIVE_TO_CONSTANT
        )

        self.fixed_intrinsic_drive_value = float(
            config.CFC_FIXED_INTRINSIC_DRIVE_VALUE
        )

        if (self.fix_intrinsic_drive_to_constant and not self.use_explicit_node_drive):
            raise ValueError("Fixed intrinsic drive requires " "use_explicit_node_drive=True.")

        self.anchor_intrinsic_drive_orientation = bool(
            config.CFC_ANCHOR_INTRINSIC_DRIVE_ORIENTATION
        )

        if (self.anchor_intrinsic_drive_orientation and not (self.fix_tau_to_constant or self.use_explicit_node_tau)):
            raise ValueError(
                "Protected-drive anchoring requires either "
                "fix_tau_to_constant=True or "
                "use_explicit_node_tau=True."
        )


        if (
            self.anchor_intrinsic_drive_orientation
            and self.hidden_size < 2
        ):
            raise ValueError(
                "Protected-drive anchoring requires "
                "hidden_size >= 2."
            )

        if self.fix_tau_to_constant:

            tau_min = float(
                config.TAU_MIN_PHYS
            )

            tau_mode = str(
                config.TAU_BOUND_MODE
            )

            if tau_mode == "sigmoid":

                tau_max = float(
                    config.TAU_MAX_PHYS
                )

                fraction = (
                    (
                        self.fixed_tau_value
                        - tau_min
                    )
                    / (
                        tau_max
                        - tau_min
                    )
                )

                if not (
                    0.0
                    < fraction
                    < 1.0
                ):
                    raise ValueError(
                        "fixed_tau_value must lie "
                        "strictly inside sigmoid "
                        "tau bounds."
                    )

                raw_value = float(
                    torch.logit(
                        torch.tensor(
                            fraction,
                            dtype=torch.float64,
                        )
                    ).item()
                )

            elif tau_mode == "softplus":

                offset = (
                    self.fixed_tau_value
                    - tau_min
                )

                if offset <= 0.0:
                    raise ValueError(
                        "fixed_tau_value must be "
                        "above tau_min_phys."
                    )

                raw_value = float(
                    torch.log(
                        torch.expm1(
                            torch.tensor(
                                offset,
                                dtype=torch.float64,
                            )
                        )
                    ).item()
                )

            else:
                raise ValueError(
                    "Unsupported tau bound mode: "
                    f"{tau_mode}"
                )

            with torch.no_grad():
                self.tau_system.weight.zero_()
                self.tau_system.bias.fill_(
                    raw_value
                )

            for parameter in (
                self.tau_system.parameters()
            ):
                parameter.requires_grad_(
                    False
                )

        if self.use_explicit_node_tau:

            initial_tau = torch.full(
                (
                    self.num_nodes,
                ),
                self.explicit_node_tau_init,
                dtype=self.tau_system.weight.dtype,
                device=self.tau_system.weight.device,
            )

            initial_raw_tau = (
                self._tau_to_raw(
                    initial_tau
                )
            )

            self.node_tau_raw = nn.Parameter(
                initial_raw_tau
            )

            # tau_system is bypassed in this architecture.
            for parameter in self.tau_system.parameters():
                parameter.requires_grad_(False)

        else:
            self.register_parameter("node_tau_raw", None, )



        if self.disable_node_bias:

            with torch.no_grad():
                self.node_bias.zero_()

            self.node_bias.requires_grad_(
                False
            )

        if self.use_explicit_node_drive:

            self.node_drive_raw = nn.Parameter(
                torch.zeros(
                    self.num_nodes
                )
            )

            if self.fix_intrinsic_drive_to_constant:

                value = self.fixed_intrinsic_drive_value

                # Realized drive is tanh(node_drive_raw),
                # so an exact fixed value must lie inside
                # the open tanh range.

                if not (-1.0 < value < 1.0):
                    raise ValueError("fixed_intrinsic_drive_value must " "lie strictly inside (-1, 1).")

                raw_value = torch.atanh(torch.tensor(value, dtype=self.node_drive_raw.dtype, device=self.node_drive_raw.device,))

                with torch.no_grad():
                    self.node_drive_raw.fill_(float(raw_value.item()))

                self.node_drive_raw.requires_grad_(False)

            # The legacy shared drive head is bypassed
            # in this diagnostic architecture.
            for parameter in (
                self.drive_head.parameters()
            ):
                parameter.requires_grad_(
                    False
                )

        else:
            self.register_parameter(
                "node_drive_raw",
                None,
            )


    def forward(
        self,
        x: torch.Tensor,
        h_prev: torch.Tensor,
        timespan: torch.Tensor | float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if x.ndim != 3 or h_prev.ndim != 3:
            raise ValueError("x and h_prev must both have shape (batch, nodes, features)")
        if x.shape[:2] != h_prev.shape[:2]:
            raise ValueError(f"x and h_prev disagree: {tuple(x.shape)} vs {tuple(h_prev.shape)}")
        if x.shape[1] != self.num_nodes:
            raise ValueError(f"Expected {self.num_nodes} nodes, got {x.shape[1]}")
        if x.shape[-1] != self.input_size:
            raise ValueError(f"Expected input feature size {self.input_size}, got {x.shape[-1]}")
        if h_prev.shape[-1] != self.hidden_size:
            raise ValueError(f"Expected hidden feature size {self.hidden_size}, got {h_prev.shape[-1]}")

        x_hidden = self.input_projection(x)
        x_biased = (
            x_hidden
            + self.node_bias.unsqueeze(0)
        )

        if self.anchor_intrinsic_drive_orientation:

            # Reserve hidden channel 0 as a protected
            # scalar mechanistic state.
            #
            # The nuisance dynamics never receive that
            # protected state or its input channel, so
            # intrinsic drive cannot leak into the flexible
            # hidden representation and be sign-inverted
            # by a later decoder.
            nuisance_x = torch.cat(
                [
                    torch.zeros_like(
                        x_biased[..., :1]
                    ),
                    x_biased[..., 1:],
                ],
                dim=-1,
            )

            nuisance_h = torch.cat(
                [
                    torch.zeros_like(
                        h_prev[..., :1]
                    ),
                    h_prev[..., 1:],
                ],
                dim=-1,
            )

            combined = torch.cat(
                [
                    nuisance_x,
                    nuisance_h,
                ],
                dim=-1,
            )

            candidate_base = self.f_neural(
                combined
            )

            intrinsic_drive = (
                self._compute_intrinsic_drive(
                    candidate_base
                )
            )

            # Generator-aligned sign convention:
            #
            #   z* = tanh(input + d)
            #
            # tanh is monotonic, so increasing d
            # always increases this protected state.
            protected_candidate = torch.tanh(
                x_hidden[..., :1]
                + intrinsic_drive
            )

            candidate = torch.cat(
                [
                    protected_candidate,
                    candidate_base[..., 1:],
                ],
                dim=-1,
            )

        else:

            combined = torch.cat(
                [
                    x_biased,
                    h_prev,
                ],
                dim=-1,
            )

            candidate_base = self.f_neural(
                combined
            )

            intrinsic_drive = (
                self._compute_intrinsic_drive(
                    candidate_base
                )
            )

            candidate = (
                candidate_base
                + intrinsic_drive
            )

        if self.fix_gate_to_one:
            gate = torch.ones_like(candidate)
        else:
            gate = self.g_gate(combined)

        if self.use_explicit_node_tau:

            if self.node_tau_raw is None:
                raise RuntimeError(
                    "Explicit node tau enabled "
                    "but node_tau_raw is missing."
                )

            tau = (
                self._tau_from_raw(
                self.node_tau_raw
                )
                .view(
                    1,
                    self.num_nodes,
                    1,
                )
                .expand(
                    candidate.shape[0],
                    -1,
                    -1,
                )
           )

        else:

            tau = self._tau_from_raw(
                self.tau_system(
                candidate
                )
             )

        dt = self._broadcast_timespan(timespan, x)
        decay = torch.exp(-dt / tau.clamp_min(1e-4))
        relaxed = decay * h_prev + (1.0 - decay) * candidate
        h_final = gate * relaxed + (1.0 - gate) * h_prev

        self.last_tau = tau
        self.last_gate = gate
        self.last_f_val = candidate
        self.last_intrinsic_drive = intrinsic_drive
        self.last_h_delta = h_final - h_prev
        return h_final, tau

    @staticmethod
    def _broadcast_timespan(timespan: torch.Tensor | float, reference: torch.Tensor) -> torch.Tensor:
        if not torch.is_tensor(timespan):
            return torch.full(
                (reference.shape[0], 1, 1),
                float(timespan),
                device=reference.device,
                dtype=reference.dtype,
            )
        dt = timespan.to(device=reference.device, dtype=reference.dtype)
        if dt.ndim == 0:
            dt = dt.view(1, 1, 1).expand(reference.shape[0], -1, -1)
        elif dt.ndim == 1:
            dt = dt.view(-1, 1, 1)
        elif dt.ndim == 2:
            dt = dt.unsqueeze(-1)
        if dt.shape[0] not in (1, reference.shape[0]):
            raise ValueError(f"Could not broadcast timespan shape {tuple(dt.shape)}")
        return dt

    def _compute_intrinsic_drive(
        self,
        candidate_base: torch.Tensor,
    ) -> torch.Tensor:
        """Return the active intrinsic-drive representation."""

        if self.use_explicit_node_drive:

            if self.node_drive_raw is None:
                raise RuntimeError(
                    "Explicit node drive requested "
                    "but node_drive_raw is missing."
                )

            node_drive = torch.tanh(
                self.node_drive_raw
            ).to(
                device=candidate_base.device,
                dtype=candidate_base.dtype,
            )

            if candidate_base.ndim == 2:
                return node_drive.unsqueeze(-1)

            if candidate_base.ndim == 3:
                return (
                    node_drive
                    .view(
                        1,
                        self.num_nodes,
                        1,
                    )
                    .expand(
                        candidate_base.shape[0],
                        -1,
                        -1,
                    )
                )

            raise ValueError(
                "Unexpected candidate_base "
                f"shape: {tuple(candidate_base.shape)}"
            )

        return torch.tanh(
            self.drive_head(
                candidate_base
            )
        )

    def _resting_candidate_base(self) -> torch.Tensor:
        hidden_zero = torch.zeros_like(self.node_bias)
        return self.f_neural(torch.cat([self.node_bias, hidden_zero], dim=-1))

    def _resting_candidate(self) -> torch.Tensor:
        candidate_base = (
            self._resting_candidate_base()
        )

        intrinsic_drive = (
            self._compute_intrinsic_drive(
                candidate_base
            )
        )

        if self.anchor_intrinsic_drive_orientation:

            protected_candidate = torch.tanh(
                intrinsic_drive
            )

            return torch.cat(
                [
                    protected_candidate,
                    candidate_base[..., 1:],
                ],
                dim=-1,
            )

        return (
            candidate_base
            + intrinsic_drive
        )

    def get_tau_values(
        self,
    ) -> torch.Tensor:

        if self.use_explicit_node_tau:

            if self.node_tau_raw is None:
                raise RuntimeError(
                    "node_tau_raw is missing."
                )

            return self._tau_from_raw(
                self.node_tau_raw
            )

        return self._tau_from_raw(
            self.tau_system(
                self._resting_candidate()
            )
        ).squeeze(-1)

    def get_tau_secs(self) -> torch.Tensor:
        return self.get_tau_values()

    def get_tau_values_avg(self) -> torch.Tensor:
        """Backward-compatible repaired alias; returns one value per node."""
        return self.get_tau_values()

    def get_intrinsic_drive(self) -> torch.Tensor:
        """Return a signed resting-state intrinsic-drive score per node."""
        return self._compute_intrinsic_drive(self._resting_candidate_base()).squeeze(-1)

    def get_causal_drive(self) -> torch.Tensor:
        """Deprecated compatibility alias for :meth:`get_intrinsic_drive`."""
        return self.get_intrinsic_drive()

    @staticmethod
    def _tau_to_raw(
        tau_seconds: torch.Tensor,
    ) -> torch.Tensor:

        tau_seconds = torch.as_tensor(
            tau_seconds
        )

        tau_min = float(
            config.TAU_MIN_PHYS
        )

        mode = str(
            config.TAU_BOUND_MODE
        )

        if mode == "sigmoid":

            tau_max = float(
                config.TAU_MAX_PHYS
            )

            if tau_max <= tau_min:
                raise ValueError(
                    "TAU_MAX_PHYS must exceed "
                    "TAU_MIN_PHYS."
                )

            fraction = (
                (
                    tau_seconds
                    - tau_min
                )
                /
                (
                    tau_max
                    - tau_min
                )
            )

            if torch.any(
                fraction <= 0.0
            ) or torch.any(
                fraction >= 1.0
            ):
                raise ValueError(
                    "Explicit tau values must lie "
                    "strictly inside sigmoid bounds."
                )

            return torch.logit(
                fraction
            )

        if mode == "softplus":

            offset = (
                tau_seconds
                - tau_min
            )

            if torch.any(
                offset <= 0.0
            ):
                raise ValueError(
                    "Explicit tau must exceed "
                    "TAU_MIN_PHYS."
                )

            return torch.log(
                torch.expm1(
                    offset
                )
            )

        raise ValueError(
            f"Unsupported tau mode: {mode}"
        )


    @staticmethod
    def _tau_from_raw(raw_tau: torch.Tensor) -> torch.Tensor:
        if getattr(config, "TAU_BOUND_MODE", "sigmoid") == "sigmoid":
            tau_min = float(config.TAU_MIN_PHYS)
            tau_max = float(config.TAU_MAX_PHYS)
            if tau_max <= tau_min:
                raise ValueError("TAU_MAX_PHYS must be larger than TAU_MIN_PHYS")
            return tau_min + (tau_max - tau_min) * torch.sigmoid(raw_tau)
        return F.softplus(raw_tau) + float(config.TAU_MIN_PHYS)
