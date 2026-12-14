"""Configuration schema for PHOTON-LSA 3-tier memory provider."""

from plugins.memory.config_schema import (
    KIND_BOOL,
    KIND_NUMBER,
    KIND_SELECT,
    KIND_TEXT,
    STORAGE_PROVIDER,
    ProviderConfigSchema,
    ProviderField,
    ProviderFieldOption,
)

CONFIG_SCHEMA = ProviderConfigSchema(
    name="lsa_memory",
    label="PHOTON-LSA 3-Tier Memory (nefon-serve)",
    storage=STORAGE_PROVIDER,
    fields=(
        ProviderField(
            key="url",
            label="Nefon Server URL",
            kind=KIND_TEXT,
            default="http://127.0.0.1:8082",
            description="Base URL of nefon-serve exposing /v1/memory/*",
            placeholder="http://127.0.0.1:8082",
            inline=True,
        ),
        ProviderField(
            key="token",
            label="Profile Bearer Token",
            kind=KIND_TEXT,
            default="",
            description="Per-profile Bearer token from nefon-serve --memory-acl (binds write_scope + read_scopes)",
            inline=True,
        ),
        ProviderField(
            key="mode",
            label="Recall Mode",
            kind=KIND_SELECT,
            default="hybrid",
            description="Retrieval strategy across allowed scopes",
            options=(
                ProviderFieldOption(value="hybrid", label="Hybrid (LSA + BM25)", description="Best overall recall (RRF fusion)"),
                ProviderFieldOption(value="lsa", label="LSA Neural Only", description="Pure Qwen4 NoPE-64d Ward Tree + Shape"),
                ProviderFieldOption(value="bm25", label="BM25 Lexical Only", description="CPU-only UTF-8 BM25 (no GPU forward)"),
            ),
            inline=True,
        ),
        ProviderField(
            key="top_k",
            label="Max Recalled Episodes",
            kind=KIND_NUMBER,
            default="5",
            description="Number of episodes prefetched before each turn",
            inline=True,
        ),
        ProviderField(
            key="auto_recall",
            label="Auto-Recall",
            kind=KIND_BOOL,
            default="true",
            description="Automatically prefetch relevant memories before each turn",
            inline=True,
        ),
        ProviderField(
            key="auto_retain",
            label="Auto-Retain",
            kind=KIND_BOOL,
            default="true",
            description="Automatically ingest completed turns into the profile write_scope",
            inline=True,
        ),
        ProviderField(
            key="use_photon",
            label="PHOTON Mode-A Ingest",
            kind=KIND_BOOL,
            default="true",
            description="Use PHOTON acceleration for long episode ingestion",
            inline=True,
        ),
    ),
)
