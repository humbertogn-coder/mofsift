"""Campaigns: rounds of select, compute outside, ingest, retrain, with a record of every step.

A campaign is a folder that keeps what was known and what was decided in each round. It never
starts a calculation: between ``prepare`` and ``ingest`` stands a person who submits the jobs.
See ``docs/campaigns.md``.
"""

from mofsift.campaign.core import Campaign, CampaignError, Round

__all__ = ["Campaign", "CampaignError", "Round"]
