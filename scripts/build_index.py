
"""Reproducible and validated FAISS index builder.

Builds a new index in indexes/faiss_index_v3/.
Never overwrites an existing target or modifies historical indexes.

Run from the project root:
    python scripts/build_index.py

Exit codes:
    0: Build completed and all validation checks passed.
    1: Build aborted or validation failed.

IMPORTANT:
This script creates a NEW index. It will not overwrite an existing
faiss_index_v3 directory.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Project paths and imports
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    EMBEDDING_MODEL,
    EMBEDDING_MODEL_REVISION,
    RAW_DATA_DIR,
)
from src.ingestion import load_documents  # noqa: E402
from src.chunking import create_chunks  # noqa: E402
from src.retrieval import create_vector_store, load_vector_store  # noqa: E402


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

TARGET_INDEX_DIR = PROJECT_ROOT / "indexes" / "faiss_index_v3"
MANIFEST_FILE = TARGET_INDEX_DIR / "build_manifest.json"
FAILURE_REPORT_FILE = TARGET_INDEX_DIR / "build_failure.json"

# These globals let the top-level exception handler distinguish a directory
# created by this run from a pre-existing index that must remain untouched.
BUILD_OWNS_TARGET_DIR = False
BUILD_STAGE = "initialization"

PROTECTED_DIRS = [
    PROJECT_ROOT / "indexes" / "faiss_index",
    PROJECT_ROOT / "indexes" / "faiss_index_backup",
    PROJECT_ROOT / "indexes" / "faiss_index_v2",
]

CHUNK_SIZE = 800
CHUNK_OVERLAP = 150



EXPECTED_SOURCES = [
    "aws/aws_network_acl_and_ephemeral_ports.pdf",
    "aws/aws_vpc_reachability_troubleshooting.pdf",
    "aws/ec2_connectivity.pdf",
    "aws/ec2_ena_driver_troubleshooting.pdf",
    "aws/ec2_eni_source_destination_check.pdf",
    "aws/ec2_failed_status_checks.pdf",
    "aws/ec2_failed_status_checks_troubleshooting.pdf",
    "aws/ec2_linux_connection_troubleshooting.pdf",
    "aws/ec2_monitoring.pdf",
    "aws/ec2_ssh_connection_troubleshooting.pdf",
    "aws/ec2_status_checks.pdf",
    "cisco/lan_switching_troubleshooting.pdf",
    "cisco/tcp_ip_troubleshooting.pdf",
    "cisco/wireless_lan_connectivity.pdf",
    "google_workspace/email_routing_delivery.pdf",
    "google_workspace/gmail_smtp_errors.pdf",
    "google_workspace/gmail_smtp_troubleshooting.pdf",
    "google_workspace/imap_pop_smtp_configuration.pdf",
    "google_workspace/smtp_relay_errors.pdf",
    "google_workspace/workspace_admin_troubleshooting.pdf",
    "microsoft/ethernet_troubleshooting.pdf",
    "microsoft/network_troubleshooting.pdf",
    "microsoft/printer_troubleshooting.pdf",
    "microsoft/wifi_troubleshooting.pdf",
    "ubuntu/dns_configuration.pdf",
    "ubuntu/firewall_configuration.pdf",
    "ubuntu/netplan_configuration.pdf",
    "ubuntu/openssh_configuration.pdf",
    "ubuntu/ubuntu_installation.pdf",
    "ubuntu/ubuntu_networking.pdf",
]

REQUIRED_METADATA_KEYS = {
    "source",
    "file_name",
    "file_type",
    "page_number",
    "start_index",
}

SMOKE_TEST_QUERY = (
    "How do I troubleshoot an SSH connection timeout on an EC2 instance?"
)

SMOKE_TEST_K = 4


# ---------------------------------------------------------------------------
# Console helpers
# ---------------------------------------------------------------------------

def _separator(char: str = "-", width: int = 70) -> str:
    return char * width


def _section(title: str) -> None:
    print(f"\n{_separator('=')}\n  {title}\n{_separator('=')}")


def _pass(message: str) -> None:
    print(f"  [PASS]  {message}")


def _fail(message: str) -> None:
    print(f"  [FAIL]  {message}")


def _info(message: str) -> None:
    print(f"  [INFO]  {message}")


def _warn(message: str) -> None:
    print(f"  [WARN]  {message}")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Fingerprints
# ---------------------------------------------------------------------------

def _sha256_file(file_path: Path) -> str:
    """Return the SHA-256 digest of a file's actual bytes."""

    digest = hashlib.sha256()

    with file_path.open("rb") as file_handle:
        for block in iter(
            lambda: file_handle.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    return digest.hexdigest()


def _corpus_fingerprint(raw_data_dir: Path) -> dict[str, Any]:
    """Hash every PDF and create a stable corpus-level digest."""

    if not raw_data_dir.exists() or not raw_data_dir.is_dir():
        raise FileNotFoundError(
            f"Raw data directory not found: {raw_data_dir}"
        )

    pdf_files = sorted(
        path
        for path in raw_data_dir.rglob("*")
        if path.is_file() and path.suffix.lower() == ".pdf"
    )

    if not pdf_files:
        raise FileNotFoundError(
            f"No PDF files found in: {raw_data_dir}"
        )

    file_hashes: dict[str, str] = {}

    for pdf_path in pdf_files:
        relative_path = pdf_path.relative_to(
            raw_data_dir
        ).as_posix()

        file_hashes[relative_path] = _sha256_file(pdf_path)

    canonical_manifest = json.dumps(
        file_hashes,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")

    combined_hash = hashlib.sha256(
        canonical_manifest
    ).hexdigest()

    return {
        "algorithm": "SHA-256",
        "combined_sha256": combined_hash,
        "files": file_hashes,
    }


def _chunk_fingerprint(chunks: list) -> str:
    """Return a deterministic SHA-256 digest for the ordered chunks."""

    digest = hashlib.sha256()

    for position, chunk in enumerate(chunks):
        metadata = {
            key: chunk.metadata.get(key)
            for key in sorted(REQUIRED_METADATA_KEYS)
        }

        record = {
            "position": position,
            "page_content": chunk.page_content,
            "metadata": metadata,
        }

        encoded = json.dumps(
            record,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")

        digest.update(
            len(encoded).to_bytes(8, byteorder="big")
        )
        digest.update(encoded)

    return digest.hexdigest()


def _discover_pdf_sources(raw_data_dir: Path) -> list[str]:
    """Return sorted PDF paths relative to raw_data_dir."""

    return sorted(
        path.relative_to(raw_data_dir).as_posix()
        for path in raw_data_dir.rglob("*")
        if path.is_file() and path.suffix.lower() == ".pdf"
    )


# ---------------------------------------------------------------------------
# Environment and source statistics
# ---------------------------------------------------------------------------

def _get_library_versions() -> dict[str, str]:
    """Return installed versions of relevant runtime libraries."""

    packages = {
        "langchain": "langchain",
        "langchain_community": "langchain-community",
        "langchain_core": "langchain-core",
        "langchain_huggingface": "langchain-huggingface",
        "langchain_text_splitters": "langchain-text-splitters",
        "faiss_cpu": "faiss-cpu",
        "pypdf": "pypdf",
        "sentence_transformers": "sentence-transformers",
    }

    versions: dict[str, str] = {}

    for key, package_name in packages.items():
        try:
            versions[key] = importlib.metadata.version(package_name)
        except importlib.metadata.PackageNotFoundError:
            versions[key] = "not_found"

    return versions


def _per_source_stats(
    documents: list,
    chunks: list,
) -> dict[str, dict[str, int]]:
    """Return page and chunk counts grouped by source PDF."""

    page_counts: dict[str, set[int]] = defaultdict(set)

    for document in documents:
        source = document.metadata.get("source", "")
        page_number = document.metadata.get("page_number")
        page_counts[source].add(page_number)

    chunk_counts: dict[str, int] = defaultdict(int)

    for chunk in chunks:
        source = chunk.metadata.get("source", "")
        chunk_counts[source] += 1

    all_sources = sorted(
        set(page_counts) | set(chunk_counts)
    )

    return {
        source: {
            "pages": len(page_counts.get(source, set())),
            "chunks": chunk_counts.get(source, 0),
        }
        for source in all_sources
    }


def _read_existing_index_count() -> dict[str, Any]:
    """Read the historical FAISS vector count without modifying it."""

    existing_index_path = (
        PROJECT_ROOT / "indexes" / "faiss_index"
    )

    index_file = existing_index_path / "index.faiss"

    if not index_file.is_file():
        return {
            "available": False,
            "vector_count": None,
            "reason": f"FAISS index file not found: {index_file}",
        }

    try:
        import faiss

        existing_index = faiss.read_index(str(index_file))

        return {
            "available": True,
            "vector_count": int(existing_index.ntotal),
            "reason": None,
        }

    except Exception as error:
        return {
            "available": False,
            "vector_count": None,
            "reason": (
                f"Could not read historical FAISS index: {error}"
            ),
        }


# ---------------------------------------------------------------------------
# Pre-build validation
# ---------------------------------------------------------------------------

def validate_source_inputs(
    actual_pdf_sources: list[str],
    ingestion_errors: list[dict],
) -> list[str]:
    """Validate source inventory and ingestion before embedding."""

    _section("PRE-BUILD SOURCE VALIDATION")

    failures: list[str] = []

    actual_set = set(actual_pdf_sources)
    expected_set = set(EXPECTED_SOURCES)

    missing_sources = sorted(expected_set - actual_set)
    unexpected_sources = sorted(actual_set - expected_set)

    if not missing_sources and not unexpected_sources:
        _pass(
            f"Found exactly {len(EXPECTED_SOURCES)} expected PDFs."
        )
    else:
        message = (
            "PDF inventory mismatch. "
            f"Missing: {missing_sources}; "
            f"unexpected: {unexpected_sources}"
        )
        _fail(message)
        failures.append(message)

    if ingestion_errors:
        message = (
            f"Ingestion reported {len(ingestion_errors)} error(s)."
        )
        _fail(message)
        failures.append(message)

        for error in ingestion_errors:
            _warn(str(error))
    else:
        _pass("No PDF/page ingestion errors were reported.")

    if failures:
        _fail(
            "Pre-build validation failed. "
            "Embedding will not start."
        )

    return failures


def validate_chunks_before_build(chunks: list) -> list[str]:
    """Reject invalid chunks before any embeddings or index files are created."""

    _section("PRE-BUILD CHUNK VALIDATION")
    failures: list[str] = []

    if not chunks:
        failures.append("Chunking produced zero chunks.")

    chunk_counts: dict[str, int] = defaultdict(int)
    metadata_errors: list[str] = []
    oversized_chunks: list[tuple[int, int]] = []
    empty_chunks: list[int] = []

    for index, chunk in enumerate(chunks):
        content = chunk.page_content
        metadata = chunk.metadata

        if not isinstance(content, str) or not content.strip():
            empty_chunks.append(index)
        elif len(content) > CHUNK_SIZE:
            oversized_chunks.append((index, len(content)))

        missing_keys = REQUIRED_METADATA_KEYS - set(metadata.keys())
        if missing_keys:
            metadata_errors.append(
                f"chunk {index}: missing keys {sorted(missing_keys)}"
            )
            continue

        expected_types = {
            "source": str,
            "file_name": str,
            "file_type": str,
            "page_number": int,
            "start_index": int,
        }

        for key, expected_type in expected_types.items():
            value = metadata.get(key)
            valid = isinstance(value, expected_type)
            if expected_type is int and isinstance(value, bool):
                valid = False
            if not valid:
                metadata_errors.append(
                    f"chunk {index}: {key} expected {expected_type.__name__}, "
                    f"got {type(value).__name__}"
                )

        source_name = metadata.get("source")
        if isinstance(source_name, str):
            chunk_counts[source_name] += 1
            if source_name not in EXPECTED_SOURCES:
                metadata_errors.append(
                    f"chunk {index}: unexpected source {source_name!r}"
                )
            expected_file_name = Path(source_name).name
            if metadata.get("file_name") != expected_file_name:
                metadata_errors.append(
                    f"chunk {index}: file_name does not match source basename"
                )

        if metadata.get("file_type") != "pdf":
            metadata_errors.append(
                f"chunk {index}: file_type must be 'pdf'"
            )

        page_number = metadata.get("page_number")
        if type(page_number) is not int or page_number < 1:
            metadata_errors.append(
                f"chunk {index}: page_number must be a positive 1-based integer"
            )

        start_index = metadata.get("start_index")
        if type(start_index) is not int or start_index < 0:
            metadata_errors.append(
                f"chunk {index}: start_index must be a non-negative integer"
            )

    zero_chunk_sources = [
        source for source in EXPECTED_SOURCES if chunk_counts.get(source, 0) == 0
    ]

    checks = [
        (
            not empty_chunks,
            "All chunks contain non-empty text.",
            f"Empty or invalid-text chunks: {empty_chunks[:10]}",
        ),
        (
            not oversized_chunks,
            f"All chunks are within the {CHUNK_SIZE}-character limit.",
            f"Oversized chunks (index, length): {oversized_chunks[:10]}",
        ),
        (
            not metadata_errors,
            "Chunk metadata and source consistency are valid.",
            f"Chunk metadata errors ({len(metadata_errors)}): {metadata_errors[:10]}",
        ),
        (
            not zero_chunk_sources,
            "Every expected PDF contributed at least one chunk.",
            f"Expected PDFs with zero chunks: {zero_chunk_sources}",
        ),
    ]

    for passed, success_message, failure_message in checks:
        if passed:
            _pass(success_message)
        else:
            _fail(failure_message)
            failures.append(failure_message)

    if failures:
        _fail("Pre-build chunk validation failed. Embedding will not start.")

    return failures


def _write_failure_report(error: BaseException) -> None:
    """Write a non-overwriting failure report for a target created by this run."""

    if not BUILD_OWNS_TARGET_DIR or not TARGET_INDEX_DIR.is_dir():
        return

    failure_report = {
        "build_status": "failed",
        "validation_status": "not_completed",
        "validated_for_use": False,
        "failed_at_utc": _utc_now(),
        "failed_stage": BUILD_STAGE,
        "error_type": type(error).__name__,
        "error_message": str(error),
        "target_index_dir": "indexes/faiss_index_v3",
        "recovery_note": (
            "This directory was created by the failed build attempt. "
            "Do not load it as a validated index. Preserve it for inspection; "
            "do not delete or overwrite it automatically."
        ),
        "build_manifest_exists": MANIFEST_FILE.is_file(),
    }

    try:
        # Exclusive creation ensures an existing report is never overwritten.
        with FAILURE_REPORT_FILE.open("x", encoding="utf-8") as report_file:
            json.dump(failure_report, report_file, indent=2, ensure_ascii=False)
            report_file.write("\n")
        _warn(f"Failure report written to: {FAILURE_REPORT_FILE}")
    except FileExistsError:
        _warn(
            "A failure report already exists; it was preserved and not overwritten."
        )
    except Exception as report_error:
        _warn(f"Could not write failure report: {report_error}")


def verify_corpus_unchanged(
    initial_fingerprint: dict[str, Any],
    raw_data_path: Path,
) -> dict[str, Any]:
    """Verify that source PDFs have not changed during the build."""

    current_fingerprint = _corpus_fingerprint(raw_data_path)

    if (
        current_fingerprint["combined_sha256"]
        != initial_fingerprint["combined_sha256"]
    ):
        raise RuntimeError(
            "The raw PDF corpus changed during the build. "
            "The generated index must not be treated as validated."
        )

    _pass("Corpus fingerprint is unchanged.")

    return current_fingerprint


# ---------------------------------------------------------------------------
# Embedding dimension validation
# ---------------------------------------------------------------------------

def get_embedding_dimension(vector_store) -> int:
    """Determine embedding dimension using the loaded embedding function."""

    embedding_function = vector_store.embedding_function

    if not hasattr(embedding_function, "embed_query"):
        raise TypeError(
            "The loaded vector store embedding function "
            "does not expose embed_query()."
        )

    probe_vector = embedding_function.embed_query(
        "Enterprise Knowledge Copilot embedding dimension check."
    )

    if not probe_vector:
        raise ValueError(
            "Embedding dimension probe returned an empty vector."
        )

    return len(probe_vector)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def run_validation(
    *,
    chunks: list,
    per_source: dict[str, dict[str, int]],
    actual_pdf_sources: list[str],
    ingestion_errors: list[dict],
    vector_count: int,
    vector_dimension: int,
    embedding_dimension: int,
    smoke_docs: list,
) -> list[str]:
    """Run final index validation and return failure messages."""

    failures: list[str] = []

    _section("FINAL VALIDATION CHECKS")

    def record(
        condition: bool,
        success_message: str,
        failure_message: str,
    ) -> None:
        if condition:
            _pass(success_message)
        else:
            _fail(failure_message)
            failures.append(failure_message)

    # 1. Target directory exists.
    record(
        TARGET_INDEX_DIR.is_dir(),
        "Target index directory exists.",
        "Target index directory was not created.",
    )

    # 2. Vector count matches chunk count.
    record(
        vector_count == len(chunks),
        f"Vector count matches chunk count: {vector_count}.",
        (
            f"Vector count ({vector_count}) does not match "
            f"chunk count ({len(chunks)})."
        ),
    )

    # 3. Vector dimension matches the actual embedding output.
    record(
        vector_dimension == embedding_dimension,
        (
            "FAISS dimension matches the embedding model: "
            f"{embedding_dimension}."
        ),
        (
            f"FAISS dimension ({vector_dimension}) does not match "
            f"embedding dimension ({embedding_dimension})."
        ),
    )

    # 4. Raw PDF inventory matches expected sources.
    actual_set = set(actual_pdf_sources)
    expected_set = set(EXPECTED_SOURCES)

    missing_sources = sorted(expected_set - actual_set)
    unexpected_sources = sorted(actual_set - expected_set)

    record(
        not missing_sources and not unexpected_sources,
        f"Raw corpus contains exactly {len(EXPECTED_SOURCES)} expected PDFs.",
        (
            "Raw PDF source list differs from the expected corpus. "
            f"Missing: {missing_sources}; "
            f"unexpected: {unexpected_sources}"
        ),
    )

    # 5. Every expected PDF produced chunks.
    zero_chunk_sources = [
        source
        for source in EXPECTED_SOURCES
        if per_source.get(source, {}).get("chunks", 0) == 0
    ]

    record(
        not zero_chunk_sources,
        "Every expected PDF contributed at least one chunk.",
        f"Expected PDFs with zero chunks: {zero_chunk_sources}",
    )

    # 6. No ingestion errors.
    record(
        len(ingestion_errors) == 0,
        "No ingestion errors were reported.",
        f"Ingestion reported {len(ingestion_errors)} error(s).",
    )

    # 7. Chunk size bound.
    oversized = [
        (index, len(chunk.page_content))
        for index, chunk in enumerate(chunks)
        if len(chunk.page_content) > CHUNK_SIZE
    ]

    record(
        not oversized,
        f"All chunks are within the {CHUNK_SIZE}-character limit.",
        (
            f"{len(oversized)} chunk(s) exceed {CHUNK_SIZE} "
            f"characters; examples: {oversized[:5]}"
        ),
    )

    # 8. Required metadata keys.
    metadata_failures = []

    for index, chunk in enumerate(chunks):
        missing_keys = (
            REQUIRED_METADATA_KEYS - set(chunk.metadata.keys())
        )

        if missing_keys:
            metadata_failures.append(
                (index, sorted(missing_keys))
            )

    record(
        not metadata_failures,
        (
            "All chunks contain required metadata keys: "
            f"{sorted(REQUIRED_METADATA_KEYS)}."
        ),
        (
            f"{len(metadata_failures)} chunk(s) are missing "
            f"metadata keys; examples: {metadata_failures[:5]}"
        ),
    )

    # 9. Metadata types.
    type_errors = []

    expected_types = {
        "source": str,
        "file_name": str,
        "file_type": str,
        "page_number": int,
        "start_index": int,
    }

    for index, chunk in enumerate(chunks):
        for key, expected_type in expected_types.items():
            value = chunk.metadata.get(key)

            valid = isinstance(value, expected_type)

            # bool is a subclass of int; reject it for numeric metadata.
            if expected_type is int and isinstance(value, bool):
                valid = False

            if not valid:
                type_errors.append(
                    f"chunk {index}: {key} expected "
                    f"{expected_type.__name__}, "
                    f"got {type(value).__name__}"
                )

    record(
        not type_errors,
        "Metadata types are correct on all chunks.",
        (
            f"{len(type_errors)} metadata type error(s); "
            f"examples: {type_errors[:5]}"
        ),
    )

    # 10. File type must be PDF.
    non_pdf_chunks = [
        index
        for index, chunk in enumerate(chunks)
        if chunk.metadata.get("file_type") != "pdf"
    ]

    record(
        not non_pdf_chunks,
        'All chunks have file_type = "pdf".',
        f"{len(non_pdf_chunks)} chunk(s) have unexpected file_type.",
    )

    # 11. Page numbers must be positive, 1-based integers.
    invalid_pages = [
        index
        for index, chunk in enumerate(chunks)
        if type(chunk.metadata.get("page_number")) is not int
        or chunk.metadata["page_number"] < 1
    ]

    record(
        not invalid_pages,
        "All chunks have positive 1-based page numbers.",
        f"{len(invalid_pages)} chunk(s) have invalid page_number values.",
    )

    # 12. start_index must be a non-negative integer.
    invalid_start_indices = [
        index
        for index, chunk in enumerate(chunks)
        if type(chunk.metadata.get("start_index")) is not int
        or chunk.metadata["start_index"] < 0
    ]

    record(
        not invalid_start_indices,
        "All chunks have non-negative start_index values.",
        (
            f"{len(invalid_start_indices)} chunk(s) have "
            "invalid start_index values."
        ),
    )

    # 13. Retrieval smoke test must return exactly k results.
    record(
        len(smoke_docs) == SMOKE_TEST_K,
        f"Retrieval smoke test returned exactly {SMOKE_TEST_K} results.",
        (
            f"Retrieval smoke test returned {len(smoke_docs)} result(s); "
            f"expected {SMOKE_TEST_K}."
        ),
    )

    return failures


# ---------------------------------------------------------------------------
# Reporting helpers
# ---------------------------------------------------------------------------

def print_spot_checks(chunks: list) -> None:
    """Print the first chunk from one PDF per publisher."""

    _section("SPOT-CHECK — FIRST CHUNK PER PUBLISHER")

    publishers_seen: set[str] = set()
    printed = 0

    for chunk in chunks:
        source = chunk.metadata.get("source", "")
        publisher = (
            source.split("/")[0]
            if "/" in source
            else "unknown"
        )

        if publisher in publishers_seen:
            continue

        publishers_seen.add(publisher)
        printed += 1

        print(f"\n  Publisher : {publisher}")
        print(f"  Source    : {source}")
        print(f"  Page      : {chunk.metadata.get('page_number')}")
        print(f"  start_idx : {chunk.metadata.get('start_index')}")
        print(f"  Length    : {len(chunk.page_content)} characters")
        print(f"  Content   : {chunk.page_content[:120]!r}")

    _info(f"Spot-checked {printed} publisher(s).")


def print_smoke_results(smoke_docs: list) -> None:
    """Print retrieved chunk summaries."""

    _section(f'SMOKE TEST — QUERY: "{SMOKE_TEST_QUERY}"')

    if not smoke_docs:
        _warn("No documents returned.")
        return

    for index, document in enumerate(smoke_docs, start=1):
        print(f"\n  Result {index}:")
        print(f"    Source  : {document.metadata.get('source')}")
        print(f"    Page    : {document.metadata.get('page_number')}")
        print(f"    Length  : {len(document.page_content)} characters")
        print(f"    Excerpt : {document.page_content[:100]!r}")


def print_per_source_table(
    per_source: dict[str, dict[str, int]],
) -> None:
    """Print per-PDF page and chunk counts."""

    _section("PER-SOURCE PAGE AND CHUNK COUNTS")

    column_width = 55

    print(
        f"\n  {'Source':<{column_width}}  "
        f"{'Pages':>5}  {'Chunks':>6}"
    )
    print(
        f"  {'-' * column_width}  "
        f"{'-----':>5}  {'------':>6}"
    )

    for source in sorted(per_source):
        stats = per_source[source]

        marker = (
            "  "
            if source in EXPECTED_SOURCES
            else " *"
        )

        print(
            f"  {source:<{column_width}}{marker}"
            f"  {stats['pages']:>5}  {stats['chunks']:>6}"
        )

    if any(
        source not in EXPECTED_SOURCES
        for source in per_source
    ):
        print("\n  * = not in expected source list")


# ---------------------------------------------------------------------------
# Main build procedure
# ---------------------------------------------------------------------------

def main() -> int:
    """Build the index, validate it, and write a detailed manifest."""

    global BUILD_STAGE, BUILD_OWNS_TARGET_DIR

    started_at = _utc_now()
    BUILD_STAGE = "startup"

    print(_separator("=", 70))
    print("  Enterprise Knowledge Copilot — Index Builder")
    print("  Target : indexes/faiss_index_v3/")
    print(f"  Started: {started_at}")
    print(_separator("=", 70))

    # Safety guard: never overwrite an existing target.
    if TARGET_INDEX_DIR.exists():
        print(
            f"\n[ABORT] Target directory already exists: "
            f"{TARGET_INDEX_DIR}\n"
            "        This script will not overwrite it.\n"
            "        Existing indexes remain untouched."
        )
        return 1

    for protected_dir in PROTECTED_DIRS:
        if not protected_dir.exists():
            _warn(
                f"Protected directory not found (expected): "
                f"{protected_dir}"
            )

    raw_data_path = PROJECT_ROOT / RAW_DATA_DIR

    # -----------------------------------------------------------------------
    # Step 1: Initial corpus fingerprint and inventory.
    # -----------------------------------------------------------------------

    _section("STEP 1 — CORPUS FINGERPRINT AND SOURCE INVENTORY")

    _info(f"Raw data directory: {raw_data_path}")

    BUILD_STAGE = "corpus_fingerprinting"
    initial_fingerprint = _corpus_fingerprint(raw_data_path)
    actual_pdf_sources = _discover_pdf_sources(raw_data_path)

    _info(f"PDF files discovered: {len(actual_pdf_sources)}")
    _info(
        f"Initial corpus SHA-256: "
        f"{initial_fingerprint['combined_sha256']}"
    )

    # -----------------------------------------------------------------------
    # Step 2: Ingestion.
    # -----------------------------------------------------------------------

    _section("STEP 2 — INGESTION")

    BUILD_STAGE = "document_ingestion"
    documents, ingestion_errors = load_documents(raw_data_path)

    _info(f"Text-bearing pages loaded: {len(documents)}")
    _info(f"Ingestion errors: {len(ingestion_errors)}")

    if not documents:
        _fail("No documents were loaded. Build cannot continue.")
        return 1

    # -----------------------------------------------------------------------
    # Step 3: Validate inventory and ingestion BEFORE embedding.
    # -----------------------------------------------------------------------

    prebuild_failures = validate_source_inputs(
        actual_pdf_sources,
        ingestion_errors,
    )

    if prebuild_failures:
        print("\n[RESULT] BUILD ABORTED BEFORE EMBEDDING.")
        return 1

    # Check that the source PDFs have not changed since fingerprinting.
    _section("STEP 3 — VERIFY CORPUS CONSISTENCY")

    verify_corpus_unchanged(
        initial_fingerprint,
        raw_data_path,
    )

    # -----------------------------------------------------------------------
    # Step 4: Chunking.
    # -----------------------------------------------------------------------

    _section("STEP 4 — CHUNKING")

    _info(f"Chunk size: {CHUNK_SIZE}")
    _info(f"Chunk overlap: {CHUNK_OVERLAP}")

    BUILD_STAGE = "chunking"
    chunks = create_chunks(
        documents,
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )

    _info(f"Chunks produced: {len(chunks)}")

    if not chunks:
        _fail("Chunking produced zero chunks. Build cannot continue.")
        return 1

    prebuild_chunk_failures = validate_chunks_before_build(chunks)

    if prebuild_chunk_failures:
        print("\n[RESULT] BUILD ABORTED BEFORE EMBEDDING.")
        return 1

    chunk_hash = _chunk_fingerprint(chunks)
    per_source = _per_source_stats(documents, chunks)

    chunk_lengths = [
        len(chunk.page_content)
        for chunk in chunks
    ]

    _info(f"Chunk fingerprint: {chunk_hash}")
    _info(f"Minimum chunk length: {min(chunk_lengths)}")
    _info(f"Maximum chunk length: {max(chunk_lengths)}")
    _info(
        f"Average chunk length: "
        f"{sum(chunk_lengths) / len(chunk_lengths):.1f}"
    )

    # Verify the corpus once more immediately before index creation.
    verify_corpus_unchanged(
        initial_fingerprint,
        raw_data_path,
    )

    # -----------------------------------------------------------------------
    # Step 5: Create FAISS index.
    # -----------------------------------------------------------------------

    _section("STEP 5 — EMBEDDING AND FAISS INDEX BUILD")

    _info(f"Embedding model: {EMBEDDING_MODEL}")
    _info(f"Embedding model revision: {EMBEDDING_MODEL_REVISION}")
    _info(f"Output directory: {TARGET_INDEX_DIR}")
    _info("Building index. This may take several minutes...")

    BUILD_STAGE = "faiss_index_creation"

    # Create the target exclusively only after all pre-build checks pass.
    # The ownership flag prevents failure handling from touching a directory
    # that existed before this build attempt.
    TARGET_INDEX_DIR.mkdir(parents=True, exist_ok=False)
    BUILD_OWNS_TARGET_DIR = True

    create_vector_store(
        chunks=chunks,
        index_dir=TARGET_INDEX_DIR,
    )

    _info("Index creation function completed.")

    # -----------------------------------------------------------------------
    # Step 6: Reload index and verify vector count and dimension.
    # -----------------------------------------------------------------------

    _section("STEP 6 — RELOAD AND VECTOR VERIFICATION")

    BUILD_STAGE = "index_reload_and_vector_verification"
    reloaded_store = load_vector_store(TARGET_INDEX_DIR)

    vector_count = int(reloaded_store.index.ntotal)
    vector_dimension = int(reloaded_store.index.d)

    _info(f"Vectors in reloaded index: {vector_count}")
    _info(f"Vector dimension: {vector_dimension}")

    embedding_dimension = get_embedding_dimension(reloaded_store)

    _info(
        f"Actual embedding model output dimension: "
        f"{embedding_dimension}"
    )

    existing_index_info = _read_existing_index_count()

    if existing_index_info["available"]:
        delta = (
            vector_count - existing_index_info["vector_count"]
        )

        sign = "+" if delta >= 0 else ""

        _info(
            "Vector count delta vs historical faiss_index: "
            f"{sign}{delta} "
            f"({vector_count} vs "
            f"{existing_index_info['vector_count']})"
        )
    else:
        _warn(
            "Historical index comparison unavailable: "
            f"{existing_index_info['reason']}"
        )

    # -----------------------------------------------------------------------
    # Step 7: Retrieval smoke test.
    # -----------------------------------------------------------------------

    _section("STEP 7 — RETRIEVAL SMOKE TEST")

    _info(f"Query: {SMOKE_TEST_QUERY!r}")
    _info(
        f"k={SMOKE_TEST_K}; "
        "MMR fetch_k=12; lambda_mult=0.7"
    )

    BUILD_STAGE = "retrieval_smoke_test"
    smoke_docs = reloaded_store.max_marginal_relevance_search(
        query=SMOKE_TEST_QUERY,
        k=SMOKE_TEST_K,
        fetch_k=12,
        lambda_mult=0.7,
    )

    print_smoke_results(smoke_docs)

    # -----------------------------------------------------------------------
    # Step 8: Check corpus again after embedding.
    # -----------------------------------------------------------------------

    _section("STEP 8 — POST-BUILD CORPUS CONSISTENCY CHECK")

    BUILD_STAGE = "post_build_corpus_consistency"
    final_fingerprint = verify_corpus_unchanged(
        initial_fingerprint,
        raw_data_path,
    )

    # -----------------------------------------------------------------------
    # Step 9: Source statistics and spot checks.
    # -----------------------------------------------------------------------

    print_per_source_table(per_source)
    print_spot_checks(chunks)

    # -----------------------------------------------------------------------
    # Step 10: Final validation.
    # -----------------------------------------------------------------------

    BUILD_STAGE = "final_validation"
    failures = run_validation(
        chunks=chunks,
        per_source=per_source,
        actual_pdf_sources=actual_pdf_sources,
        ingestion_errors=ingestion_errors,
        vector_count=vector_count,
        vector_dimension=vector_dimension,
        embedding_dimension=embedding_dimension,
        smoke_docs=smoke_docs,
    )

    # -----------------------------------------------------------------------
    # Step 11: Write build manifest.
    # -----------------------------------------------------------------------

    _section("STEP 11 — WRITE BUILD MANIFEST")

    chunk_lengths = [
        len(chunk.page_content)
        for chunk in chunks
    ]

    source_set = set(actual_pdf_sources)
    expected_set = set(EXPECTED_SOURCES)

    validation_passed = len(failures) == 0

    manifest = {
        "built_at_utc": _utc_now(),
        "build_started_at_utc": started_at,
        "target_index_dir": "indexes/faiss_index_v3",

        "build_status": "completed",

        "validation_status": (
            "passed"
            if validation_passed
            else "failed"
        ),

        "validated_for_use": validation_passed,

        "build_config": {
            "chunk_size": CHUNK_SIZE,
            "chunk_overlap": CHUNK_OVERLAP,
            "embedding_model": str(EMBEDDING_MODEL),
            "embedding_model_revision": EMBEDDING_MODEL_REVISION,
            "model_revision_pinned": True,
            "raw_data_dir": str(RAW_DATA_DIR),
            "splitter": "RecursiveCharacterTextSplitter",
            "add_start_index": True,
        },

        "corpus": {
            "fingerprint_algorithm": "SHA-256",
            "initial_fingerprint_sha256": (
                initial_fingerprint["combined_sha256"]
            ),
            "final_fingerprint_sha256": (
                final_fingerprint["combined_sha256"]
            ),
            "corpus_unchanged_during_build": (
                initial_fingerprint["combined_sha256"]
                == final_fingerprint["combined_sha256"]
            ),
            "file_hashes_sha256": final_fingerprint["files"],
            "pdf_count": len(actual_pdf_sources),
            "expected_pdf_count": len(EXPECTED_SOURCES),
            "total_text_bearing_pages_ingested": len(documents),
            "ingestion_error_count": len(ingestion_errors),
            "ingestion_errors": ingestion_errors,
        },

        "chunks": {
            "count": len(chunks),
            "fingerprint_algorithm": "SHA-256",
            "ordered_fingerprint_sha256": chunk_hash,
            "length_min": min(chunk_lengths),
            "length_max": max(chunk_lengths),
            "length_avg": round(
                sum(chunk_lengths) / len(chunk_lengths),
                1,
            ),
        },

        "index": {
            "chunk_count": len(chunks),
            "vector_count": vector_count,
            "vector_dimension": vector_dimension,
            "embedding_output_dimension": embedding_dimension,
            "dimension_check_passed": (
                vector_dimension == embedding_dimension
            ),
            "historical_index_comparison": existing_index_info,
            "delta_vs_faiss_index": (
                vector_count - existing_index_info["vector_count"]
                if existing_index_info["available"]
                else None
            ),
        },

        "metadata_schema": {
            "required_keys": sorted(REQUIRED_METADATA_KEYS),
            "key_types": {
                "source": "str",
                "file_name": "str",
                "file_type": "str (always 'pdf')",
                "page_number": "int (1-based physical PDF page)",
                "start_index": "int (0-based offset within page text)",
            },
        },

        "per_source_stats": per_source,

        "source_manifest": {
            "expected": sorted(EXPECTED_SOURCES),
            "actual": actual_pdf_sources,
            "missing": sorted(expected_set - source_set),
            "unexpected": sorted(source_set - expected_set),
        },

        "validation": {
            "checks_passed": validation_passed,
            "failure_count": len(failures),
            "failures": failures,
        },

        "environment": {
            "python_version": sys.version,
            "library_versions": _get_library_versions(),
        },
    }

    BUILD_STAGE = "manifest_writing"
    with MANIFEST_FILE.open(
        "w",
        encoding="utf-8",
    ) as manifest_file:
        json.dump(
            manifest,
            manifest_file,
            indent=2,
            ensure_ascii=False,
        )
        manifest_file.write("\n")

    _info(f"Manifest written to: {MANIFEST_FILE}")

    # -----------------------------------------------------------------------
    # Step 12: Final result.
    # -----------------------------------------------------------------------

    BUILD_STAGE = "final_summary"
    _section("FINAL SUMMARY")

    _info(f"Chunks: {len(chunks)}")
    _info(f"Vectors: {vector_count}")
    _info(f"Vector dimension: {vector_dimension}")
    _info(f"Embedding output dimension: {embedding_dimension}")
    _info(f"Raw PDF sources: {len(actual_pdf_sources)}")
    _info(f"Text-bearing pages ingested: {len(documents)}")
    _info(f"Ingestion errors: {len(ingestion_errors)}")
    _info(f"Smoke-test results: {len(smoke_docs)}")

    validation_message = (
        "PASSED"
        if validation_passed
        else f"FAILED ({len(failures)} failure(s))"
    )

    _info(f"Validation: {validation_message}")

    if failures:
        print(
            "\n[RESULT] BUILD COMPLETED, BUT VALIDATION FAILED."
        )
        print(
            "         Do not treat this index as validated for use."
        )

        for failure in failures:
            print(f"         - {failure}")

        return 1

    print(
        "\n[RESULT] BUILD SUCCESSFUL. "
        "ALL VALIDATION CHECKS PASSED."
    )
    print(f"         Index: {TARGET_INDEX_DIR}")
    print(f"         Manifest: {MANIFEST_FILE}")

    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as error:
        print(
            f"\n[FATAL] Index build aborted during {BUILD_STAGE}: "
            f"{type(error).__name__}: {error}"
        )
        _write_failure_report(error)
        raise
