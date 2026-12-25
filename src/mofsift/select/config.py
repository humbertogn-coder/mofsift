"""The ``select`` section of the config.

This module must not import :mod:`mofsift.config` (which imports it) nor anything slow: it is
read on every run, whether the selection is enabled or not.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from mofsift.filters import validate_expression

Strategy = Literal[
    "greedy",
    "random",
    "lcb",
    "ucb",
    "maxmin",
    "pareto",
    "weighted_sum",
    "per_cost",
    "mofal_acquisition",
]
Direction = Literal["minimise", "maximise"]
Scaling = Literal["zscore", "range", "none"]

DEFAULT_MEAN_COLUMN = "prediction"
DEFAULT_SPREAD_COLUMN = "prediction_uncertainty"
DEFAULT_OOD_COLUMN = "prediction_ood"
MOFAL_SPREAD_COLUMN = "prediction_sigma_tree"
"""The spread the study's acquisition used: the standard deviation over all trees (decision D11)."""
MOFAL_KAPPA, MOFAL_ALPHA, MOFAL_BETA = 1.0, 0.3, 0.5
"""The constants of the study (``src/mofal/acquisition.py:17`` of the reference repository)."""


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_default=True)


class ObjectiveConfig(_Model):
    """One objective of the strategies pareto and weighted_sum."""

    column: str = Field(min_length=1, description="A numeric column of the table.")
    direction: Direction = Field("minimise", description="Whether a smaller or a larger value is better.")
    weight: float = Field(
        1.0, gt=0, description="Weight in weighted_sum (relative to the other objectives); unused by pareto."
    )


class AcquisitionConfig(_Model):
    """Settings of the strategy mofal_acquisition, the acquisition rule of the reference study:
    score = mean - kappa * spread - alpha / max(1, N_group) + beta * I_ood, lower is better."""

    alpha: float = Field(
        MOFAL_ALPHA,
        ge=0,
        description="Bonus for groups with few labels, in the unit of the mean column. 0.3 in the study.",
    )
    beta: float = Field(
        MOFAL_BETA,
        ge=0,
        description="Penalty for rows flagged as outside the applicability domain, in the unit of the "
        "mean column. 0.5 in the study.",
    )
    group_column: str = Field(
        "topology", min_length=1, description="Column whose label counts enter the bonus (the net)."
    )
    labels_per_group: dict[str, int] = Field(
        default_factory=dict,
        description="N_group: accepted labels already held per value of group_column, e.g. {pcu: 3, "
        "cds: 4}. A group that is not listed has none. The counts are fixed while a batch is chosen; "
        "0 and 1 give the same bonus.",
    )

    @field_validator("labels_per_group")
    @classmethod
    def _counts(cls, v: dict[str, int]) -> dict[str, int]:
        bad = sorted(k for k, n in v.items() if n < 0)
        if bad:
            raise ValueError(f"label counts cannot be negative: {', '.join(bad)}")
        return dict(sorted(v.items()))


class CostConfig(_Model):
    """Cost of computing one row (for example core-hours of a DFT calculation), and a budget."""

    source: Literal["none", "column", "power_law"] = Field(
        "none",
        description="none = no cost; column = read it from a column of the table; power_law = "
        "coefficient * size_column ** exponent with the coefficients given here. There are no default "
        "coefficients: a cost model has to be fitted to your own compute logs.",
    )
    column: str | None = Field(None, description="The cost column (source: column). Missing stays missing.")
    unit: str | None = Field(
        None, description="Unit of the cost, e.g. core_h. Required when source is not none."
    )
    coefficient: float | None = Field(
        None, gt=0, description="Prefactor of the power law, in the cost unit (source: power_law)."
    )
    exponent: float | None = Field(None, description="Exponent of the power law (source: power_law).")
    size_column: str = Field(
        "n_atoms", min_length=1, description="Column the power law is applied to (source: power_law)."
    )
    budget: float | None = Field(
        None,
        gt=0,
        description="Largest summed cost of the batch, in the cost unit. A row that does not fit is "
        "passed over and the walk goes on; forced rows count and are not tested. null = no budget.",
    )

    @model_validator(mode="after")
    def _complete(self) -> CostConfig:
        if self.source == "none":
            if self.budget is not None:
                raise ValueError("budget needs a cost: set source to column or power_law")
            return self
        if not (self.unit or "").strip():
            raise ValueError("unit is required when source is not none (for example core_h)")
        if self.source == "column" and not self.column:
            raise ValueError("source 'column' needs column")
        if self.source == "power_law" and (self.coefficient is None or self.exponent is None):
            raise ValueError("source 'power_law' needs coefficient and exponent (there are no defaults)")
        return self


class SelectConfig(_Model):
    """Optional stage after filter: choose a batch among the eligible rows under a strategy and
    constraints. No row is removed; the choice and its reason are columns. Off by default."""

    enabled: bool = Field(
        False,
        description="true = 'mofsift run' runs the stage after filter and the export carries its "
        "columns; false = nothing changes.",
    )
    strategy: Strategy = Field(
        "greedy",
        description="How the eligible rows are ranked: greedy (one column), random (seeded), lcb "
        "(mean - kappa * spread, minimised), ucb (mean + kappa * spread, maximised), maxmin "
        "(diversity in feature space), pareto (non-dominated sorting), weighted_sum (scalarised "
        "objectives), per_cost (benefit per unit cost, maximised), mofal_acquisition (the rule of the "
        "reference study). See docs/candidate-selection.md.",
    )
    batch_size: int | None = Field(
        None, ge=1, description="Number of rows to choose. Required when enabled is true."
    )
    batch: str = Field(
        "batch-1", min_length=1, description="Label of the batch, written to the column select_batch."
    )
    column: str = Field(
        DEFAULT_MEAN_COLUMN,
        min_length=1,
        description="The column greedy ranks by, and the benefit of per_cost (which must not be negative).",
    )
    direction: Direction = Field(
        "minimise", description="For greedy: whether a smaller or a larger value of column is better."
    )
    mean_column: str = Field(
        DEFAULT_MEAN_COLUMN,
        min_length=1,
        description="Predicted value used by lcb, ucb and mofal_acquisition.",
    )
    spread_column: str | None = Field(
        None,
        description="Spread of the prediction used by lcb, ucb and mofal_acquisition. null = "
        "prediction_uncertainty for lcb and ucb, prediction_sigma_tree for mofal_acquisition.",
    )
    ood_column: str = Field(
        DEFAULT_OOD_COLUMN,
        min_length=1,
        description="True/false column of mofal_acquisition: the row lies outside the applicability domain.",
    )
    kappa: float = Field(
        MOFAL_KAPPA, ge=0, description="Weight of the spread in lcb, ucb and mofal_acquisition."
    )
    seed: int | None = Field(
        None, ge=0, description="Seed of the strategy random. null = the seed at the top of the config."
    )
    objectives: list[ObjectiveConfig] = Field(
        default_factory=list, description="The objectives of pareto (two or more) and weighted_sum."
    )
    normalisation: Scaling = Field(
        "range",
        description="How weighted_sum puts the objectives on one scale, over the ranked rows: range = "
        "(x - best) / (worst - best); zscore = (x - mean) / population standard deviation; none = as "
        "they are.",
    )
    features: list[str] = Field(
        default_factory=list, description="Numeric columns that span the feature space of maxmin."
    )
    standardisation: Scaling = Field(
        "zscore",
        description="How maxmin scales each feature before Euclidean distances are taken, over the "
        "ranked rows: zscore, range or none. A constant feature contributes nothing.",
    )
    acquisition: AcquisitionConfig = Field(default_factory=AcquisitionConfig)
    caps: dict[str, int] = Field(
        default_factory=dict,
        description="Largest number of rows of the batch per value of a column, for any number of "
        "columns, e.g. {topology: 4, primary_metal: 2}.",
    )
    forced: list[str] = Field(
        default_factory=list,
        description="Record IDs taken first, in this order. They count toward the batch size, the "
        "caps and the budget and are not tested against the caps or the budget.",
    )
    forced_not_eligible: Literal["error", "skip"] = Field(
        "error",
        description="A forced row that is not eligible: error = stop and name it; skip = leave it out "
        "and say so in select_reason.",
    )
    eligible: list[str] = Field(
        default_factory=list,
        description="Conditions a row must satisfy to be considered, in the language of the filters, "
        "e.g. 'n_atoms <= 160'. A row for which a condition is undecided is not eligible.",
    )
    require_filter_pass: bool = Field(
        True,
        description="Rows with filter_pass false are not eligible. false = the filters do not decide "
        "eligibility.",
    )
    tie_break: list[str] = Field(
        default_factory=list,
        description="Columns compared in ascending order when two rows have the same score. The "
        "record ID is always the last key, so the order is total.",
    )
    cost: CostConfig = Field(default_factory=CostConfig)

    @field_validator("caps")
    @classmethod
    def _caps_positive(cls, v: dict[str, int]) -> dict[str, int]:
        bad = sorted(k for k, n in v.items() if n < 1)
        if bad:
            raise ValueError(f"a cap must be at least 1: {', '.join(bad)}")
        return v

    @field_validator("forced", "features", "tie_break")
    @classmethod
    def _unique(cls, v: list[str], info) -> list[str]:
        seen: set[str] = set()
        dup = sorted({x for x in v if x in seen or seen.add(x)})
        if dup:
            raise ValueError(f"duplicate {info.field_name}: {', '.join(dup)}")
        return v

    @field_validator("eligible")
    @classmethod
    def _conditions_parse(cls, v: list[str]) -> list[str]:
        for expression in v:
            validate_expression(expression)
        return v

    @model_validator(mode="after")
    def _consistent(self) -> SelectConfig:
        if self.enabled and self.batch_size is None:
            raise ValueError("enabled: true needs batch_size")
        if self.batch_size is not None and len(self.forced) > self.batch_size:
            raise ValueError(f"{len(self.forced)} forced rows do not fit in a batch of {self.batch_size}")
        names = [o.column for o in self.objectives]
        if len(set(names)) != len(names):
            raise ValueError("each objective column may appear once")
        if self.strategy == "pareto" and len(names) < 2:
            raise ValueError("strategy 'pareto' needs two or more objectives")
        if self.strategy == "weighted_sum" and not names:
            raise ValueError("strategy 'weighted_sum' needs objectives")
        if self.strategy == "maxmin" and not self.features:
            raise ValueError("strategy 'maxmin' needs features")
        if self.strategy == "per_cost" and self.cost.source == "none":
            raise ValueError("strategy 'per_cost' needs a cost: set cost.source")
        return self

    def spread(self) -> str:
        """The spread column in force (``spread_column``, or the default of the strategy)."""
        if self.spread_column:
            return self.spread_column
        return MOFAL_SPREAD_COLUMN if self.strategy == "mofal_acquisition" else DEFAULT_SPREAD_COLUMN
