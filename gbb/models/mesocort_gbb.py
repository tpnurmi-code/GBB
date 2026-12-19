"""Full Glass-Box Brain model."""

from __future__ import annotations

from contextlib import nullcontext

import torch
import torch.nn.functional as F
from torch import nn

from gbb.config import config
from gbb.models.cfc import CfCLayer
from gbb.models.feature_extractors import (
    H1_CNN_Extractor,
    H2_MLP_Extractor,
    H3_CNNLSTM_Extractor,
    H4_LSTM_Extractor,
    H5_LocalTransformer_Extractor,
    H6_GlobalTransformer_Extractor,
)
from gbb.models.hemodynamics import HemodynamicObservationHead
from gbb.models.kan import (
    ExplicitLinearGraphLayer,
    ExplicitRBFGraphLayer,
    MultiHeadFastKANLayer,
)
from gbb.models.stimulus import StimulusTemporalEncoder


class MesocortGBB(nn.Module):
    """Feature extractor -> FastKAN graph -> CfC dynamics -> observation head."""

    def __init__(
        self,
        num_nodes: int,
        time_points: int,
        freeze_extractor: bool = False,
        sensory_mask: torch.Tensor | None = None,
        model_type: str | None = None,
        hidden_dim: int | None = None,
        use_hemodynamic_head: bool | None = None,
        allow_all_nodes: bool = False,
    ) -> None:

        super().__init__()
        if num_nodes <= 0 or time_points <= 0:
            raise ValueError("num_nodes and time_points must be positive")

        self.num_nodes = int(num_nodes)
        self.time_points = int(time_points)
        self.model_type = str(model_type or config.MODEL_TYPE).upper()
        self.freeze_extractor = bool(freeze_extractor)

        self.stimulus_mode = str(config.STIMULUS_MODE).upper()

        if self.stimulus_mode not in {"EVENTS", "DENSE", "NONE"}:
            raise ValueError(f"Unknown STIMULUS_MODE: {self.stimulus_mode}")

        self.stimulus_enabled = self.stimulus_mode != "NONE"
        self.allow_all_nodes = bool(allow_all_nodes)

        self.use_hemodynamic_head = (
            bool(config.USE_HEMODYNAMIC_HEAD)
            if use_hemodynamic_head is None
            else bool(use_hemodynamic_head)
        )

        feature_dim = int(hidden_dim or config.FEAT_EXT_HIDDEN)
        target_dim = int(config.CFC_BACKBONE_UNITS)
        self.extractor = self._build_extractor(feature_dim)
        self.adapter: nn.Module = (
            nn.Identity() if feature_dim == target_dim else nn.Linear(feature_dim, target_dim)
        )

        if self.freeze_extractor:
            for parameter in self.extractor.parameters():
                parameter.requires_grad_(False)
            self.extractor.eval()

        self.graph_mode = str(config.GRAPH_MODE).lower()

        self.explicit_linear_graph = None
        self.explicit_rbf_graph = None

        self.last_explicit_linear_message = None
        self.last_explicit_rbf_message = None


        if self.graph_mode == "attention":
            self.kan_layers = nn.ModuleList(
                [
                    MultiHeadFastKANLayer(
                        num_nodes=self.num_nodes,
                        in_dim=target_dim,
                        out_dim=target_dim,
                        num_heads=int(config.KAN_HEADS),
                        num_basis=int(config.KAN_BASIS_FUNCTIONS),
                    )
                    for _ in range(int(config.KAN_LAYERS))
                ]
            )

        elif self.graph_mode == "explicit_linear":
            if not bool(config.CFC_ANCHOR_INTRINSIC_DRIVE_ORIENTATION):
                raise ValueError("explicit_linear graph mode requires " "the protected CfC state channel.")

            if abs(float(config.GRAPH_MIX) - 1.0) > 1e-12:
                raise ValueError("explicit_linear graph mode requires " "graph_mix=1.0.")

            self.kan_layers = (nn.ModuleList())

            self.explicit_linear_graph = (ExplicitLinearGraphLayer(num_nodes=self.num_nodes, init_scale=float(config.EXPLICIT_LINEAR_INIT_SCALE),))
        elif self.graph_mode == "explicit_rbf":

            if not bool(
                config.CFC_ANCHOR_INTRINSIC_DRIVE_ORIENTATION
            ):

                raise ValueError(
                    "explicit_rbf graph mode requires "
                    "the protected CfC state channel."
                )

            if abs(float(config.GRAPH_MIX) - 1.0) > 1e-12:
                raise ValueError(
                    "explicit_rbf graph mode requires "
                    "graph_mix=1.0."
                )

            self.kan_layers = nn.ModuleList()

            self.explicit_rbf_graph = (
                ExplicitRBFGraphLayer(
                    num_nodes=self.num_nodes,
                    num_basis=int(
                        config.EXPLICIT_RBF_NUM_BASIS
                    ),
                    grid_min=float(
                        config.EXPLICIT_RBF_GRID_MIN
                    ),
                    grid_max=float(
                        config.EXPLICIT_RBF_GRID_MAX
                    ),
                    sigma=float(
                        config.EXPLICIT_RBF_SIGMA
                    ),
                    init_scale=float(
                        config.EXPLICIT_RBF_INIT_SCALE
                    ),
                )
            )
        else:
            raise ValueError("Unknown graph mode: " f"{self.graph_mode!r}")

        self.cfc = CfCLayer(target_dim, target_dim, self.num_nodes)
        self.fmri_step_proj = nn.Linear(1, target_dim)
        self.stim_encoder = StimulusTemporalEncoder(in_channels=int(config.STIMULUS_INPUT_CHANNELS), hidden_dim=target_dim, kernel_size=int(config.STIM_ENCODER_KERNEL),)
        # Retained for the explicit static-stimulus ablation path.
        self.stim_proj = nn.Linear(int(config.STIMULUS_INPUT_CHANNELS), target_dim)
        self.dropout = nn.Dropout(float(config.DROPOUT))
        self.norm_decoder = nn.LayerNorm(target_dim)
        self.decoder = nn.Linear(target_dim, int(config.PREDICTION_HORIZON))

        self.anchor_intrinsic_drive_orientation = bool(
            config.CFC_ANCHOR_INTRINSIC_DRIVE_ORIENTATION
        )

        if self.anchor_intrinsic_drive_orientation:

            if target_dim < 2:
                raise ValueError(
                    "Protected-drive readout requires "
                    "target_dim >= 2."
                )

            self.drive_nuisance_norm = nn.LayerNorm(
                target_dim - 1
            )

            self.drive_nuisance_decoder = nn.Linear(
                target_dim - 1,
                int(
                    config.PREDICTION_HORIZON
                ),
            )

            gain_init = float(config.CFC_DRIVE_READOUT_GAIN_INIT)

            if gain_init <= 0.0:
                raise ValueError("drive_readout_gain_init must " "be positive.")


            self.drive_readout_per_horizon = bool(config.CFC_DRIVE_READOUT_PER_HORIZON)
            self.drive_readout_use_trajectory = bool(config.CFC_DRIVE_READOUT_USE_TRAJECTORY)
            self.drive_temporal_logits = None

            if self.drive_readout_per_horizon:
                gain_initial_values = torch.full((int(config.PREDICTION_HORIZON),), gain_init, dtype=torch.float32,)

            else:
                gain_initial_values = torch.tensor(gain_init, dtype=torch.float32,)

            raw_gain_init = torch.log(torch.expm1(gain_initial_values))
            self.drive_readout_raw_gain = (nn.Parameter(raw_gain_init))

            if self.drive_readout_use_trajectory:

                if not self.drive_readout_per_horizon:
                    raise ValueError("Trajectory drive readout requires " "drive_readout_per_horizon=True.")

                temporal_logits = torch.zeros((int(config.PREDICTION_HORIZON), int(time_points),), dtype=torch.float32,)

                # Start close to D8b:
                # initially emphasize the final protected state,
                # while allowing earlier states to acquire weight.
                temporal_logits[:, -1] = float(config.CFC_DRIVE_TEMPORAL_FINAL_LOGIT_INIT)
                self.drive_temporal_logits = nn.Parameter(temporal_logits)

        else:

            self.drive_nuisance_norm = None
            self.drive_nuisance_decoder = None

            self.register_parameter(
                "drive_readout_raw_gain",
                None,
            )
        self.hemo_head = HemodynamicObservationHead(
            kernel_size=int(config.HEMO_KERNEL_SIZE),
            init_mode=str(config.HEMO_INIT),
            num_nodes=(
                self.num_nodes
                if bool(
                    config.HEMO_NODE_SPECIFIC_GAIN_BIAS
                )
                else None
                ),
            )

        if sensory_mask is None:
            if not self.stimulus_enabled:
                sensory_mask = torch.zeros(
                    self.num_nodes,
                    1,
                    dtype=torch.float32,
                )
            elif self.allow_all_nodes:
                sensory_mask = torch.ones(
                    self.num_nodes,
                    1,
                    dtype=torch.float32,
                )
            else:
                raise ValueError(
                    "sensory_mask is required when stimulus input is enabled. "
                    "Set allow_all_nodes=True only for an intentional "
                    "whole-network ablation."
                )

        sensory_mask = torch.as_tensor(
            sensory_mask,
            dtype=torch.float32,
        ).reshape(-1)

        if sensory_mask.numel() != self.num_nodes:
            raise ValueError(
                f"sensory_mask contains {sensory_mask.numel()} values; expected {self.num_nodes}"
            )

        if not torch.isfinite(sensory_mask).all():
            raise ValueError("sensory_mask contains non-finite values")

        if not torch.all((sensory_mask == 0) | (sensory_mask == 1)):
            raise ValueError("sensory_mask must be binary (0 or 1)")

        selected_nodes = int(sensory_mask.sum().item())

        if self.stimulus_enabled and selected_nodes == 0:
            raise ValueError("sensory_mask selects no nodes while stimulus input is enabled")

        if not self.stimulus_enabled and selected_nodes != 0:
            raise ValueError("STIMULUS_MODE='NONE' requires an empty sensory_mask")

        if selected_nodes == self.num_nodes and not self.allow_all_nodes:
            raise ValueError(
                "sensory_mask selects every node. Set allow_all_nodes=True "
                "only for an intentional whole-network ablation."
            )

        self.register_buffer(
            "sensory_mask",
            sensory_mask.reshape(self.num_nodes, 1),
        )
        self.last_kan_input: torch.Tensor | None = None

    def _build_extractor(self, hidden_dim: int) -> nn.Module:
        common = dict(input_length=self.time_points, hidden_dim=hidden_dim)
        dropout = float(config.FEAT_EXT_DROPOUT)
        if self.model_type == "H1":
            return H1_CNN_Extractor(
                **common,
                layers=int(config.CNN_LAYERS),
                dropout=dropout,
                stride=int(config.CNN_STRIDE),
            )
        if self.model_type == "H2":
            return H2_MLP_Extractor(
                **common,
                layers=int(config.MLP_LAYERS),
                dropout=dropout,
            )
        if self.model_type == "H3":
            return H3_CNNLSTM_Extractor(
                **common,
                dropout=dropout,
                cnn_layers=int(config.CNN_LAYERS),
                rnn_layers=int(config.RNN_LAYERS),
                stride=int(config.CNN_STRIDE),
            )
        if self.model_type == "H4":
            return H4_LSTM_Extractor(
                **common,
                dropout=dropout,
                rnn_layers=int(config.RNN_LAYERS),
            )
        if self.model_type == "H5":
            return H5_LocalTransformer_Extractor(
                **common,
                layers=int(config.TRANSFORMER_LAYERS),
                dropout=dropout,
                attention_radius=int(config.LOCAL_ATTENTION_RADIUS),
            )
        if self.model_type == "H6":
            return H6_GlobalTransformer_Extractor(
                **common,
                layers=int(config.TRANSFORMER_LAYERS),
                dropout=dropout,
            )
        raise ValueError(f"Unknown MODEL_TYPE: {self.model_type}")

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_extractor:
            self.extractor.eval()
        return self

    def forward(
        self,
        fmri_window: torch.Tensor,
        stim_window: torch.Tensor | None,
        adj: torch.Tensor | None,
        return_head_weights: bool = False,
    ):
        if fmri_window.ndim != 3:
            raise ValueError(
                f"Expected fmri_window=(batch,time,nodes), got {tuple(fmri_window.shape)}"
            )
        batch_size, time_points, num_nodes = fmri_window.shape
        if time_points != self.time_points or num_nodes != self.num_nodes:
            raise ValueError(
                f"Expected time/nodes ({self.time_points}, {self.num_nodes}), "
                f"got ({time_points}, {num_nodes})"
            )
        expected_stimulus_shape = (
            batch_size,
            time_points,
            int(config.STIMULUS_INPUT_CHANNELS),
        )

        if self.stimulus_enabled:
            if stim_window is None:
                raise ValueError(
                    f"stim_window is required when STIMULUS_MODE={self.stimulus_mode!r}"
                )

            if tuple(stim_window.shape) != expected_stimulus_shape:
                raise ValueError(
                    f"Expected stim_window={expected_stimulus_shape}, "
                    f"got {tuple(stim_window.shape)}"
                )

            if not torch.isfinite(stim_window).all():
                raise ValueError("stim_window contains non-finite values")

        else:
            if stim_window is not None:
                if tuple(stim_window.shape) != expected_stimulus_shape:
                    raise ValueError(
                        "Expected a zero placeholder stimulus with shape "
                        f"{expected_stimulus_shape}; got "
                        f"{tuple(stim_window.shape)}"
                    )

                if not torch.isfinite(stim_window).all():
                    raise ValueError("stim_window contains non-finite values")

                if torch.count_nonzero(stim_window).item() != 0:
                    raise ValueError(
                        "A non-zero stim_window was supplied while STIMULUS_MODE='NONE'"
                    )

            stim_window = None

        per_node_series = fmri_window.permute(0, 2, 1).reshape(
            batch_size * num_nodes, time_points, 1
        )
        context_manager = torch.no_grad() if self.freeze_extractor else nullcontext()
        with context_manager:
            extracted = self.extractor(per_node_series)
        context = self.adapter(extracted).reshape(batch_size, num_nodes, -1)

        if bool(config.CFC_USE_FMRI_STEP_INPUT):
            drives = self.fmri_step_proj(fmri_window.unsqueeze(-1))
        else:
            # Generative diagnostic:
            # do not inject observed fMRI into the CfC.
            # Stimulus is added below in the normal way.
            drives = torch.zeros(batch_size, time_points, num_nodes, self.cfc.input_size, device=fmri_window.device, dtype=fmri_window.dtype,)

        if bool(config.CFC_USE_EXTRACTOR_CONTEXT_IN_DRIVE):
            drives = (drives + context.unsqueeze(1))

        if stim_window is not None:
            mask = self.sensory_mask.view(1, 1, num_nodes, 1)
            if bool(config.USE_TEMPORAL_STIM_ENCODER):
                stimulus_sequence = self.stim_encoder(stim_window)
                drives = drives + stimulus_sequence.unsqueeze(2) * mask
            else:
                stimulus_static = self.stim_proj(stim_window.mean(dim=1))
                drives = drives + stimulus_static[:, None, None, :] * mask

        self.last_kan_input = drives[:, -1]
        if bool(config.CFC_INITIAL_HIDDEN_FROM_CONTEXT):
            hidden = context
        else:
            hidden = torch.zeros_like(context)

        total_attention: torch.Tensor | None = None
        all_head_weights: list[torch.Tensor] | None = [] if return_head_weights else None
        timespan = torch.full((batch_size, 1), float(config.TR), device=fmri_window.device, dtype=fmri_window.dtype,)
        protected_state_history = ([] if (self.anchor_intrinsic_drive_orientation and self.drive_readout_use_trajectory) else None)

        for time_index in range(time_points):
            local_drive = (drives[:, time_index,])

            if (self.graph_mode == "explicit_linear"):
                if (self.explicit_linear_graph is None):
                    raise RuntimeError("Explicit linear graph " "was not initialized.")

                # Previous protected scalar neural state.
                #
                # Shape:
                #   (batch, nodes)
                previous_state = (hidden[..., 0])
                recurrent_scalar = (self.explicit_linear_graph(previous_state))

                # Inject recurrent connectivity only into
                # the protected mechanistic channel.
                protected_input = (local_drive[..., :1] + recurrent_scalar.unsqueeze(-1))

                graph_state = torch.cat([protected_input, local_drive[..., 1:], ], dim=-1,)
                self.last_explicit_linear_message = (recurrent_scalar.detach())
            elif self.graph_mode == "explicit_rbf":

                if self.explicit_rbf_graph is None:
                    raise RuntimeError(
                    "Explicit RBF graph "
                    "was not initialized."
                )

                previous_state = (
                    hidden[..., 0]
                )

                recurrent_scalar = (
                    self.explicit_rbf_graph(
                    previous_state
                    )
                )

                protected_input = (
                    local_drive[..., :1]
                    + recurrent_scalar.unsqueeze(
                    -1
                    )
                )

                graph_state = torch.cat(
                    [
                        protected_input,
                        local_drive[..., 1:],
                    ],
                    dim=-1,
                )

                self.last_explicit_rbf_message = (
                    recurrent_scalar.detach()
                )
            else:
                graph_state = (local_drive)

                for layer in self.kan_layers:
                    (neighbor_message, attention_map, head_weights, ) = layer(graph_state, adj,)

                    graph_state = (graph_state + neighbor_message)

                    total_attention = (attention_map if total_attention is None else (total_attention + attention_map))

                    if (all_head_weights is not None):
                        all_head_weights.append(head_weights)

                graph_mix = float(config.GRAPH_MIX)
                graph_state = (graph_mix * graph_state + (1.0 - graph_mix) * local_drive)

            hidden, _ = self.cfc(graph_state, hidden, timespan,)

            if (protected_state_history is not None):
                protected_state_history.append(hidden[..., 0])

        if total_attention is None:
            average_attention = None
        else:
            average_attention = total_attention / (time_points * max(1, len(self.kan_layers)))

        if self.anchor_intrinsic_drive_orientation:

            if (
                self.drive_nuisance_norm is None
                or self.drive_nuisance_decoder is None
                or self.drive_readout_raw_gain is None
            ):
                raise RuntimeError(
                    "Protected-drive readout "
                    "was not initialized."
                )

            if self.drive_readout_use_trajectory:

                if (self.drive_temporal_logits is None or protected_state_history is None or not protected_state_history):
                    raise RuntimeError("Protected-state trajectory " "was not collected.")

                # (B, T, N)
                protected_trajectory = torch.stack(protected_state_history, dim=1,)

                # (H, T), positive and normalized.
                temporal_weights = F.softmax(self.drive_temporal_logits, dim=-1,)

                # Each forecast horizon gets its own
                # positive weighted summary of the
                # protected trajectory.
                #
                # (B,T,N) x (H,T) -> (B,N,H)
                protected_prediction = torch.einsum("btn,ht->bnh", protected_trajectory, temporal_weights,)

                self.last_drive_temporal_weights = (temporal_weights.detach())

            else:

                # D8 / D8b behavior.
                protected_prediction = (hidden[..., :1])

            nuisance_state = (hidden[..., 1:])

            nuisance_state = (
                self.drive_nuisance_norm(
                    self.dropout(
                        nuisance_state
                    )
                )
            )

            nuisance_prediction = (
                self.drive_nuisance_decoder(
                    nuisance_state
                )
            )

            # Strictly positive readout:
            # d -> protected state -> prediction
            # therefore has a fixed orientation.
            readout_gain = (
                F.softplus(
                    self.drive_readout_raw_gain
                )
                + 1e-6
            )

            self.last_drive_readout_gain = (
                readout_gain.detach()
            )

            decoded = F.hardtanh(
                nuisance_prediction
                + (
                    readout_gain * protected_prediction
                ),
                min_val=-4.0,
                max_val=4.0,
            )

        else:

            hidden = self.norm_decoder(
                self.dropout(hidden)
            )

            decoded = F.hardtanh(
                self.decoder(hidden),
                min_val=-4.0,
                max_val=4.0,
            )

        if bool(
            config.CFC_RESIDUAL_PREDICTION_FROM_LAST_FMRI
        ):

            neural_prediction = (
                fmri_window[:, -1, :, None]
                + decoded
            )

        else:

            neural_prediction = decoded

        # decoder produces:
        #     (batch, nodes, horizon)
        #
        # Public GBB prediction interface is:
        #     (batch, horizon, nodes)
        neural_prediction = (
            neural_prediction
            .permute(0, 2, 1)
            .contiguous()
        )

        prediction = (
            self.hemo_head(
                neural_prediction
            )
            if self.use_hemodynamic_head
            else neural_prediction
        )

        return (
            prediction,
            average_attention,
            hidden,
            all_head_weights,
        )

    def forward_explicit_linear_sequence(
        self,
        sensory_input: torch.Tensor,
        *,
        dt: float,
    ) -> torch.Tensor:
        """Run D12c dynamics at neural time resolution.

        Parameters
        ----------
        sensory_input
            Node-wise sensory input with shape
            (batch, time, nodes).
        dt
            Neural integration interval in seconds.

        Returns
        -------
        torch.Tensor
            Protected scalar neural trajectory with
            shape (batch, time, nodes).

        The state at time index zero is exactly zero.
        Updates begin at index one, matching the D12c
        synthetic generator.
        """

        if self.graph_mode != "explicit_linear":
            raise RuntimeError(
                "forward_explicit_linear_sequence "
                "requires graph_mode="
                "'explicit_linear'."
            )

        if self.explicit_linear_graph is None:
            raise RuntimeError(
                "Explicit linear graph "
                "was not initialized."
            )

        if sensory_input.ndim != 3:
            raise ValueError(
                "Expected sensory_input="
                "(batch,time,nodes), "
                f"got {tuple(sensory_input.shape)}"
            )

        (
            batch_size,
            time_points,
            num_nodes,
        ) = sensory_input.shape

        if num_nodes != self.num_nodes:
            raise ValueError(
                f"Expected {self.num_nodes} nodes, "
                f"got {num_nodes}"
            )

        if dt <= 0.0:
            raise ValueError(
                "dt must be positive."
            )

        hidden = torch.zeros(
            batch_size,
            num_nodes,
            self.cfc.hidden_size,
            device=sensory_input.device,
            dtype=sensory_input.dtype,
        )

        states = [
            hidden[..., 0]
        ]

        timespan = torch.full(
            (
                batch_size,
                1,
            ),
            float(dt),
            device=sensory_input.device,
            dtype=sensory_input.dtype,
        )

        for time_index in range(
            1,
            time_points,
        ):

            previous_state = (
                hidden[..., 0]
            )

            recurrent = (
                self.explicit_linear_graph(
                    previous_state
                )
            )

            protected_input = (
                sensory_input[
                    :,
                    time_index,
                    :,
                ]
                + recurrent
            )

            nuisance_input = torch.zeros(
                batch_size,
                num_nodes,
                self.cfc.input_size - 1,
                device=sensory_input.device,
                dtype=sensory_input.dtype,
            )

            cfc_input = torch.cat(
                [
                    protected_input.unsqueeze(
                        -1
                    ),
                    nuisance_input,
                ],
                dim=-1,
            )

            hidden, _ = self.cfc(
                cfc_input,
                hidden,
                timespan,
            )

            states.append(
                hidden[..., 0]
            )

        return torch.stack(
            states,
            dim=1,
        )
    def forward_explicit_rbf_sequence(
        self,
        sensory_input: torch.Tensor,
        *,
        dt: float,
    ) -> torch.Tensor:
        """D13 RBF mechanistic-isolation forward pass.

        Parameters
        ----------
        sensory_input
            (batch, neural_time, nodes)

        dt
            Neural integration interval.

        Returns
        -------
        torch.Tensor
            Protected neural trajectory with shape
            (batch, neural_time, nodes).

        State convention:
            state[:, 0] = 0
            updates begin at t=1.
        """

        if self.graph_mode != "explicit_rbf":
            raise RuntimeError(
                "forward_explicit_rbf_sequence "
                "requires graph_mode="
                "'explicit_rbf'."
            )

        if self.explicit_rbf_graph is None:
            raise RuntimeError(
                "Explicit RBF graph "
                "was not initialized."
            )

        if sensory_input.ndim != 3:
            raise ValueError(
                "Expected sensory_input="
                "(batch,time,nodes), "
                f"got {tuple(sensory_input.shape)}"
            )

        (
            batch_size,
            time_points,
            num_nodes,
        ) = sensory_input.shape

        if num_nodes != self.num_nodes:
            raise ValueError(
                f"Expected {self.num_nodes} nodes, "
                f"got {num_nodes}"
            )

        if dt <= 0.0:
            raise ValueError(
                "dt must be positive."
            )

        hidden = torch.zeros(
            batch_size,
            num_nodes,
            self.cfc.hidden_size,
            device=sensory_input.device,
            dtype=sensory_input.dtype,
        )

        states = [
            hidden[..., 0]
        ]

        timespan = torch.full(
            (
                batch_size,
                1,
            ),
            float(dt),
            device=sensory_input.device,
            dtype=sensory_input.dtype,
        )

        for time_index in range(
            1,
            time_points,
        ):

            previous_state = (
                hidden[..., 0]
            )

            recurrent = (
                self.explicit_rbf_graph(
                    previous_state
                )
            )

            protected_input = (
                sensory_input[
                    :,
                    time_index,
                    :,
                ]
                + recurrent
            )

            nuisance_input = torch.zeros(
                batch_size,
                num_nodes,
                self.cfc.input_size - 1,
                device=sensory_input.device,
                dtype=sensory_input.dtype,
            )

            cfc_input = torch.cat(
                [
                    protected_input.unsqueeze(
                        -1
                    ),
                    nuisance_input,
                ],
                dim=-1,
            )

            hidden, _ = self.cfc(
                cfc_input,
                hidden,
                timespan,
            )

            states.append(
                hidden[..., 0]
            )

        return torch.stack(
            states,
            dim=1,
        )

    @property
    def explicit_rbf_coefficients(
        self,
    ) -> torch.Tensor:

        if self.explicit_rbf_graph is None:
            raise RuntimeError(
                "Model is not using "
                "explicit_rbf graph mode."
            )

        return (
            self.explicit_rbf_graph.coefficients
        )


    @property
    def explicit_rbf_local_gain(
        self,
    ) -> torch.Tensor:

        if self.explicit_rbf_graph is None:
            raise RuntimeError(
                "Model is not using "
                "explicit_rbf graph mode."
            )

        return (
            self.explicit_rbf_graph.local_gain
        )
    @property
    def explicit_connectivity(
        self,
    ) -> torch.Tensor:

        if self.explicit_linear_graph is None:
            raise RuntimeError(
                "Model is not using "
                "explicit_linear graph mode."
            )

        return (
            self.explicit_linear_graph.weight
        )

    @property
    def tau_values(self) -> torch.Tensor:
        return self.cfc.get_tau_values()

    @property
    def intrinsic_drive(self) -> torch.Tensor:
        return self.cfc.get_intrinsic_drive()

    @property
    def causal_drive(self) -> torch.Tensor:
        """Deprecated compatibility alias for ``intrinsic_drive``."""
        return self.intrinsic_drive
