from __future__ import annotations

import io
import json
import re
import hashlib
from collections import defaultdict
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from pyvis.network import Network
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator

RDLogger.DisableLog("rdApp.error")
RDLogger.DisableLog("rdApp.warning")


# =========================================================
# PAGE CONFIGURATION
# =========================================================
st.set_page_config(
    page_title="Biosynthetic Plausibility Mapper",
    page_icon="🌿",
    layout="wide",
)

# -----------------------------
# LOGOs (optional)
# -----------------------------
STATIC_DIR = Path(__file__).parent / "static"
for logo_name in ["LAABio.png", "biosynthetic_plausibility_mapper_logo_transp.png"]: 
    p = STATIC_DIR / logo_name
    try:
        from PIL import Image
        st.sidebar.image(Image.open(p), use_container_width=True)
    except Exception:
        pass

st.sidebar.divider()

st.sidebar.markdown("by LAABio-IPPN-UFRJ (08-2026)")

st.sidebar.link_button("🇧🇷 Tutorial", "https://github.com/RicardoMBorges/Biosynthetic-Plausibility-Mapper/blob/main/LEIAME.md")

st.sidebar.link_button("🇺🇸 Tutorial", "https://github.com/RicardoMBorges/Biosynthetic-Plausibility-Mapper/blob/main/README.md")


APP_TITLE = "Biosynthetic Plausibility Mapper"
V31_STATE_SCHEMA_VERSION = "v31_prospective_holdout_evaluation_23_persistent_runs"
APP_DIR = Path(__file__).resolve().parent

PLANTCYC_DB_DIR = APP_DIR / "plantcyc_atlas_db"
PLANTCYC_COMPOUNDS = PLANTCYC_DB_DIR / "atlas_compounds.csv"
PLANTCYC_CURATED_EDGES = PLANTCYC_DB_DIR / "atlas_curated_edges.csv"
PLANTCYC_PATHWAYS = PLANTCYC_DB_DIR / "atlas_pathways.csv"
PLANTCYC_REACTIONS = PLANTCYC_DB_DIR / "atlas_reactions.csv"

DEFAULT_DB_CANDIDATES = [
    APP_DIR / "LOTUS_2021_03_simple.csv",
    APP_DIR / "LOTUS_2021_03_simple(2).csv",
]

CORE_COLUMNS = [
    "record_id",
    "name",
    "smiles",
    "inchikey",
    "lotus_id",
    "class",
    "superclass",
    "pathway",
    "organism",
    "taxonomy",
    "chemical_identity_key",
    "chemical_identity_key_broad",
]

MATCH_COLUMNS = ["chemical_identity_key", "inchikey", "lotus_id", "smiles", "name"]

COLUMN_ALIASES = {
    "id": "record_id",
    "compound_id": "record_id",
    "compoundid": "record_id",
    "recordid": "record_id",
    "record_id": "record_id",
    "lotus_id": "lotus_id",
    "lotusid": "lotus_id",
    "lotus id": "lotus_id",
    "compound": "name",
    "compound_name": "name",
    "compound name": "name",
    "metabolite": "name",
    "metabolite_name": "name",
    "molecule_name": "name",
    "name": "name",
    "smiles": "smiles",
    "canonical_smiles": "smiles",
    "canonical smiles": "smiles",
    "isomeric_smiles": "smiles",
    "isomeric smiles": "smiles",
    "inchi_key": "inchikey",
    "inchi key": "inchikey",
    "inchikey": "inchikey",
    "chemical_class": "class",
    "chemical class": "class",
    "class_name": "class",
    "class": "class",
    "superclass_name": "superclass",
    "superclass": "superclass",
    "pathway_name": "pathway",
    "pathway": "pathway",
    "biosynthetic_pathway": "pathway",
    "organism_name": "organism",
    "species": "organism",
    "organism": "organism",
    "taxonomy": "taxonomy",
    "taxon": "taxonomy",
    "source": "source",
    "target": "target",
    "from": "source",
    "to": "target",
    "reaction": "reaction",
    "reaction_type": "reaction",
    "enzyme_name": "enzyme",
    "enzyme": "enzyme",
    "evidence_type": "evidence",
    "evidence": "evidence",
    "confidence_score": "confidence",
    "confidence": "confidence",
    "directed": "directed",
}

BASELINE_V1 = {
    "label": "Structural Engine v1 — pathway-aware baseline",
    "recall_at_5": 0.40,
    "recall_at_10": 0.55,
    "recall_at_20": 0.55,
    "mrr": 0.233,
    "median_rank": 9.5,
    "mean_rank": 160.6,
    "median_similarity": 0.701,
    "pathways_tested": 20,
}


ENGINE_V2A_WEIGHTS = {
    "structure": 0.60,
    "class_context": 0.20,
    "transformation": 0.20,
}

BASELINE_V2A = {
    "label": "Engine v2a — structure + class + generic transformation",
    "recall_at_5": 0.45,
    "recall_at_10": 0.50,
    "recall_at_20": 0.60,
    "mrr": 0.2913,
    "median_rank": 10.0,
    "mean_rank": 146.15,
    "pathways_tested": 20,
}

ENGINE_V2B_WEIGHTS = {
    "structure": 0.45,
    "class_context": 0.15,
    "reaction_context": 0.40,
}

BASELINE_V2B = {
    "label": "Engine v2b — reaction-aware mass-pattern baseline",
    "recall_at_5": 0.40,
    "recall_at_10": 0.55,
    "recall_at_20": 0.60,
    "mrr": 0.2379,
    "median_rank": 8.5,
    "mean_rank": 62.45,
    "pathways_tested": 20,
}

ENGINE_V2C_WEIGHTS = {
    "structure": 0.45,
    "class_context": 0.15,
    "reaction_context": 0.40,
}

BASELINE_V2C = {
    "label": "Engine v2c — chemically conditioned multiplicative baseline",
    "recall_at_5": 0.35,
    "recall_at_10": 0.45,
    "recall_at_20": 0.60,
    "mrr": 0.2564,
    "median_rank": 12.0,
    "mean_rank": 580.1,
    "pathways_tested": 20,
}

ENGINE_V2D_WEIGHTS = {
    "structure": 0.45,
    "class_context": 0.15,
    "reaction_context": 0.40,
}

# Evidence states used by v2d.
CHEMICAL_COMPATIBLE = 1.00
CHEMICAL_PARTIAL = 0.75
CHEMICAL_UNKNOWN = 0.45
CHEMICAL_INCOMPATIBLE = 0.05

REACTION_AWARE_MASS_TOLERANCE = 0.050

PLAUSIBILITY_WEIGHTS = {
    # Engine v3 baseline study-level plausibility.
    "curated_reaction_support": 0.35,
    "co_detected_pathway": 0.30,
    "network_context": 0.20,
    "structural_context": 0.15,
}

V3_LEVEL2_BASELINE = {
    "label": "Engine v3 Level 2 baseline",
    "challenge_auroc": 0.915,
    "challenge_auprc": 0.679,
    "top1_accuracy": 0.65,
    "top3_accuracy": 0.80,
    "median_true_rank": 1.0,
    "negative_margin_fraction": 0.35,
}

V31_WEIGHTS = {
    # v3.1 reduces the reward for a single best local connection and adds
    # global coherence with the complete observed context.
    "curated_reaction_support": 0.25,
    "co_detected_pathway": 0.20,
    "network_context": 0.15,
    "global_context_coherence": 0.25,
    "structural_context": 0.15,
}

V31_COHERENCE_WEIGHTS = {
    "direct_reaction_coverage": 0.35,
    "pathway_coverage": 0.30,
    "network_coverage": 0.35,
}


TRANSFORMATIONS = [
    (2.01565, "redox / ±H₂"),
    (14.01565, "methylation / ±CH₂"),
    (15.99491, "hydroxylation / ±O"),
    (18.01056, "hydration / dehydration"),
    (28.03130, "ethylation / ±C₂H₄"),
    (42.01056, "acetylation / ±C₂H₂O"),
    (68.06260, "prenylation / ±C₅H₈"),
    (79.95682, "sulfation / ±SO₃"),
    (132.04226, "pentosylation / ±C₅H₈O₄"),
    (146.05791, "deoxyhexosylation / ±C₆H₁₀O₄"),
    (162.05282, "hexosylation / ±C₆H₁₀O₅"),
    (176.03209, "glucuronidation / ±C₆H₈O₆"),
]

NODE_COLORS = {
    "detected": "#D62728",
    "curated": "#2CA02C",
    "candidate": "#7EA6C9",
    "orphan": "#B6B6B6",
}




def _stable_run_signature(*parts: Any) -> str:
    """Compact deterministic signature used to prevent duplicate analysis runs."""
    h = hashlib.sha256()
    for part in parts:
        if isinstance(part, bytes):
            payload = part
        elif isinstance(part, pd.DataFrame):
            if part.empty:
                payload = b"<empty-dataframe>"
            else:
                # Stable across reruns and independent of Python object identity.
                hashed = pd.util.hash_pandas_object(part, index=True).values.tobytes()
                payload = hashed + repr(tuple(part.columns)).encode("utf-8")
        else:
            payload = repr(part).encode("utf-8", errors="replace")
        h.update(len(payload).to_bytes(8, "little", signed=False))
        h.update(payload)
    return h.hexdigest()


def _session_object_signature(keys: list[str]) -> tuple[Any, ...]:
    """Very cheap in-session signature for passive export snapshots."""
    signature: list[Any] = []
    for key in keys:
        value = st.session_state.get(key)
        if isinstance(value, pd.DataFrame):
            signature.append((key, id(value), value.shape))
        elif isinstance(value, dict):
            signature.append((key, id(value), len(value)))
        elif value is None:
            signature.append((key, None))
        else:
            try:
                signature.append((key, id(value), len(value)))
            except Exception:
                signature.append((key, id(value), type(value).__name__))
    return tuple(signature)


def passive_download_button(container: Any, *args: Any, **kwargs: Any) -> Any:
    """
    Render a Streamlit download control without rerunning the app when clicked.

    Modern Streamlit supports on_click="ignore" specifically for passive
    downloads. Keeping this in one wrapper guarantees the same behavior for
    every download button in the application, including buttons inside columns.
    """
    kwargs.setdefault("on_click", "ignore")
    return container.download_button(*args, **kwargs)



def build_benchmark_results_zip() -> bytes:
    """Build a benchmark-only ZIP from all benchmark results available in session state."""
    buffer = io.BytesIO()

    def add_csv(zf, filename, value):
        if value is None:
            return False
        if isinstance(value, pd.DataFrame):
            if value.empty:
                return False
            zf.writestr(filename, value.to_csv(index=False).encode("utf-8"))
            return True
        if isinstance(value, dict):
            if not value:
                return False
            df = pd.DataFrame([{"parameter": k, "value": v} for k, v in value.items()])
            zf.writestr(filename, df.to_csv(index=False).encode("utf-8"))
            return True
        return False

    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        exports = [
            ("legacy/engine_v1_trials.csv", "benchmark_results"),
            ("legacy/engine_v2a_trials.csv", "benchmark_v2a_results"),
            ("legacy/engine_v2b_trials.csv", "benchmark_v2b_results"),
            ("legacy/engine_v2c_trials.csv", "benchmark_v2c_results"),
            ("legacy/engine_v2d_trials.csv", "benchmark_v2d_results"),
            ("legacy/settings.csv", "benchmark_settings"),
            ("v3_level1/trials.csv", "v3_benchmark_trials"),
            ("v3_level1/candidates.csv", "v3_benchmark_candidates"),
            ("v3_level1/summary.csv", "v3_benchmark_summary"),
            ("v3_level1/settings.csv", "v3_benchmark_settings"),
            ("v3_level2/trials.csv", "v3_l2_trials_df"),
            ("v3_level2/candidates.csv", "v3_l2_candidates"),
            ("v3_level2/decoy_type_summary.csv", "v3_l2_type_summary"),
            ("v3_level2/summary.csv", "v3_l2_summary"),
            ("v3_level2/settings.csv", "v3_l2_settings"),
            ("prospective_holdout/evaluated_holdouts.csv", "prospective_holdout_results"),
            ("prospective_holdout/summary.csv", "prospective_holdout_summary"),
            ("prospective_holdout/tier_summary.csv", "prospective_holdout_tier_summary"),
            ("prospective_holdout/settings.csv", "prospective_holdout_settings"),
        ]
        for filename, key in exports:
            add_csv(zf, filename, st.session_state.get(key))

        diagnostics_added = False
        cands = st.session_state.get("v3_l2_candidates")
        trials = st.session_state.get("v3_l2_trials_df")
        if isinstance(cands, pd.DataFrame) and isinstance(trials, pd.DataFrame):
            if not cands.empty and not trials.empty and "v31_score" in cands.columns and "score_margin_v31" in trials.columns:
                try:
                    diagnostics = diagnose_v31_negative_margin_trials(cands, trials)
                    diagnostics_added = add_csv(zf, "v3_level2/v31_failure_diagnostics.csv", diagnostics)
                except Exception:
                    pass

        files = sorted(zf.namelist())
        def status(prefix):
            return "INCLUDED" if any(x.startswith(prefix) for x in files) else "NOT RUN / NOT AVAILABLE"

        manifest = (
            "Biosynthetic Plausibility Mapper - Benchmark Results Archive\n"
            "===================================================\n\n"
            "This ZIP contains benchmark outputs only.\n\n"
            "BENCHMARK STATUS\n"
            "----------------\n"
            f"Legacy Engine Benchmark (v1-v2d): {status('legacy/')}\n"
            f"Engine v3 Level 1 - Hard Structural Decoys: {status('v3_level1/')}\n"
            f"Engine v3/v3.1 Level 2 - Biosynthetic Adversarial Decoys: {status('v3_level2/')}\n"
            f"Prospective Holdout Evaluation: {status('prospective_holdout/')}\n"
            f"v3.1 failure diagnostics: {'INCLUDED' if diagnostics_added else 'NOT GENERATED / NOT AVAILABLE'}\n\n"
            "FILES INCLUDED\n"
            "--------------\n"
            + ("\n".join("- " + x for x in files) if files else "- No benchmark files available.")
            + "\n"
        )
        zf.writestr("README.txt", manifest.encode("utf-8"))

    return buffer.getvalue()


def build_complete_results_zip(
    graph: nx.DiGraph,
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    html: str,
    matched: pd.DataFrame,
    unmatched: pd.DataFrame,
    resolved: pd.DataFrame,
) -> bytes:
    """
    Build one ZIP containing every result currently available in the session.

    The archive always includes the network exports and study matching tables.
    Experimental/benchmark exports are added when their corresponding analyses
    have already been run in the current Streamlit session.
    """
    buffer = io.BytesIO()

    def add_csv(zf: zipfile.ZipFile, filename: str, value: Any) -> None:
        if value is None:
            return
        if isinstance(value, pd.DataFrame):
            zf.writestr(
                filename,
                value.to_csv(index=False).encode("utf-8"),
            )
        elif isinstance(value, dict):
            df = pd.DataFrame(
                [{"parameter": key, "value": val} for key, val in value.items()]
            )
            zf.writestr(
                filename,
                df.to_csv(index=False).encode("utf-8"),
            )

    with zipfile.ZipFile(
        buffer,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
    ) as zf:
        # ----------------------------------------------------
        # Core atlas/network results
        # ----------------------------------------------------
        add_csv(zf, "network/plant_atlas_nodes.csv", nodes)
        add_csv(zf, "network/plant_atlas_edges.csv", edges)
        add_csv(
            zf,
            "network/plant_atlas_matched_study_annotations.csv",
            matched,
        )
        add_csv(
            zf,
            "network/plant_atlas_unmatched_study_annotations.csv",
            unmatched,
        )
        add_csv(
            zf,
            "network/plant_atlas_resolved_curated_edges.csv",
            resolved,
        )
        add_csv(
            zf,
            "network/plant_atlas_candidate_prioritization.csv",
            st.session_state.get("candidate_prioritization"),
        )

        zf.writestr(
            "network/plant_atlas_network.graphml",
            graphml_bytes(graph),
        )
        zf.writestr(
            "network/plant_atlas_network.html",
            html.encode("utf-8"),
        )
        zf.writestr(
            "network/plant_atlas_cytoscape_style.xml",
            cytoscape_style_xml(),
        )

        # ----------------------------------------------------
        # Experimental v3.1 assessment
        # ----------------------------------------------------
        add_csv(
            zf,
            "experimental/plant_atlas_experimental_v31_biosynthetic_assessment.csv",
            st.session_state.get("experimental_v31_results"),
        )
        add_csv(
            zf,
            "experimental/plant_atlas_experimental_v31_summary.csv",
            st.session_state.get("experimental_v31_summary"),
        )
        add_csv(
            zf,
            "experimental/plant_atlas_experimental_plausibility_diagnostics.csv",
            st.session_state.get("experimental_v31_diagnostics"),
        )
        add_csv(
            zf,
            "experimental/plant_atlas_experimental_cases_requiring_review.csv",
            st.session_state.get("experimental_v31_review"),
        )
        add_csv(
            zf,
            "experimental/plant_atlas_experimental_identity_reconciliation.csv",
            st.session_state.get("experimental_identity_reconciliation"),
        )
        add_csv(
            zf,
            "experimental/plant_atlas_unsupported_coverage_audit.csv",
            st.session_state.get("experimental_unsupported_coverage_audit"),
        )
        add_csv(
            zf,
            "experimental/plant_atlas_unsupported_coverage_audit_summary.csv",
            st.session_state.get("experimental_unsupported_coverage_audit_summary"),
        )
        add_csv(
            zf,
            "experimental/plant_atlas_biosynthetic_assessability.csv",
            st.session_state.get("experimental_biosynthetic_assessability"),
        )
        add_csv(
            zf,
            "experimental/plant_atlas_biosynthetic_assessability_summary.csv",
            st.session_state.get("experimental_biosynthetic_assessability_summary"),
        )
        add_csv(
            zf,
            "experimental/plant_atlas_experimental_module_support_evidence.csv",
            st.session_state.get("experimental_v31_module_evidence"),
        )
        add_csv(
            zf,
            "experimental/plant_atlas_experimental_validation_audit.csv",
            st.session_state.get("experimental_validation_audit"),
        )
        add_csv(
            zf,
            "experimental/plant_atlas_experimental_validation_expected_vs_calculated.csv",
            st.session_state.get("experimental_validation_confusion"),
        )
        add_csv(
            zf,
            "experimental/plant_atlas_experimental_validation_audit_summary.csv",
            st.session_state.get("experimental_validation_audit_summary"),
        )
        add_csv(
            zf,
            "experimental/plant_atlas_experimental_validation_set_v2_draft.csv",
            st.session_state.get("experimental_validation_set_v2"),
        )
        add_csv(
            zf,
            "experimental/plant_atlas_experimental_validation_set_v2_final_review.csv",
            st.session_state.get("experimental_validation_set_v2_final_review"),
        )
        add_csv(
            zf,
            "experimental/plant_atlas_experimental_validation_set_v2_final_summary.csv",
            st.session_state.get("experimental_validation_set_v2_final_summary"),
        )
        add_csv(
            zf,
            "experimental/plant_atlas_experimental_direct_anchor_vs_current_state.csv",
            st.session_state.get("experimental_direct_anchor_vs_current_state"),
        )
        add_csv(
            zf,
            "experimental/plant_atlas_experimental_direct_anchor_vs_expected_v2.csv",
            st.session_state.get("experimental_direct_anchor_vs_expected_v2"),
        )

        # ----------------------------------------------------
        # Legacy benchmark
        # ----------------------------------------------------
        legacy_exports = [
            ("benchmark/legacy/engine_v1_trials.csv", "benchmark_results"),
            ("benchmark/legacy/engine_v2a_trials.csv", "benchmark_v2a_results"),
            ("benchmark/legacy/engine_v2b_trials.csv", "benchmark_v2b_results"),
            ("benchmark/legacy/engine_v2c_trials.csv", "benchmark_v2c_results"),
            ("benchmark/legacy/engine_v2d_trials.csv", "benchmark_v2d_results"),
            ("benchmark/legacy/settings.csv", "benchmark_settings"),
        ]
        for filename, state_key in legacy_exports:
            add_csv(zf, filename, st.session_state.get(state_key))

        # ----------------------------------------------------
        # Engine v3 Level 1
        # ----------------------------------------------------
        level1_exports = [
            ("benchmark/v3_level1/trials.csv", "v3_benchmark_trials"),
            ("benchmark/v3_level1/candidates.csv", "v3_benchmark_candidates"),
            ("benchmark/v3_level1/summary.csv", "v3_benchmark_summary"),
            ("benchmark/v3_level1/settings.csv", "v3_benchmark_settings"),
        ]
        for filename, state_key in level1_exports:
            add_csv(zf, filename, st.session_state.get(state_key))

        # ----------------------------------------------------
        # Engine v3/v3.1 Level 2
        # ----------------------------------------------------
        level2_exports = [
            ("benchmark/v3_level2/trials.csv", "v3_l2_trials_df"),
            ("benchmark/v3_level2/candidates.csv", "v3_l2_candidates"),
            ("benchmark/v3_level2/decoy_type_summary.csv", "v3_l2_type_summary"),
            ("benchmark/v3_level2/summary.csv", "v3_l2_summary"),
            ("benchmark/v3_level2/settings.csv", "v3_l2_settings"),
        ]
        for filename, state_key in level2_exports:
            add_csv(zf, filename, st.session_state.get(state_key))

        # ----------------------------------------------------
        # Prospective holdout evaluation (Benchmark-only)
        # ----------------------------------------------------
        prospective_exports = [
            ("benchmark/prospective_holdout/evaluated_holdouts.csv", "prospective_holdout_results"),
            ("benchmark/prospective_holdout/summary.csv", "prospective_holdout_summary"),
            ("benchmark/prospective_holdout/tier_summary.csv", "prospective_holdout_tier_summary"),
            ("benchmark/prospective_holdout/settings.csv", "prospective_holdout_settings"),
        ]
        for filename, state_key in prospective_exports:
            add_csv(zf, filename, st.session_state.get(state_key))

        # Failure diagnostics can be regenerated from stored Level 2 tables.
        l2_candidates = st.session_state.get("v3_l2_candidates")
        l2_trials = st.session_state.get("v3_l2_trials_df")
        if (
            isinstance(l2_candidates, pd.DataFrame)
            and isinstance(l2_trials, pd.DataFrame)
            and not l2_candidates.empty
            and not l2_trials.empty
            and "v31_score" in l2_candidates.columns
            and "score_margin_v31" in l2_trials.columns
        ):
            try:
                diagnostics = diagnose_v31_negative_margin_trials(
                    l2_candidates,
                    l2_trials,
                )
                add_csv(
                    zf,
                    "benchmark/v3_level2/v31_failure_diagnostics.csv",
                    diagnostics,
                )
            except Exception:
                pass

        # ----------------------------------------------------
        # Manifest
        # ----------------------------------------------------
        available = sorted(zf.namelist())

        def status_from_prefix(prefix: str) -> str:
            return (
                "INCLUDED"
                if any(name.startswith(prefix) for name in available)
                else "NOT RUN / NOT AVAILABLE"
            )

        atlas_status = (
            "INCLUDED"
            if any(name.startswith("network/") for name in available)
            else "NOT AVAILABLE"
        )
        experimental_status = status_from_prefix("experimental/")
        legacy_status = status_from_prefix("benchmark/legacy/")
        level1_status = status_from_prefix("benchmark/v3_level1/")
        level2_status = status_from_prefix("benchmark/v3_level2/")
        prospective_status = status_from_prefix("benchmark/prospective_holdout/")

        failure_diagnostics_status = (
            "INCLUDED"
            if "benchmark/v3_level2/v31_failure_diagnostics.csv" in available
            else (
                "NOT GENERATED"
                if level2_status == "INCLUDED"
                else "NOT RUN / NOT AVAILABLE"
            )
        )

        manifest = (
            "Biosynthetic Plausibility Mapper — complete results archive\n"
            "==================================================\n\n"
            "This ZIP contains all result files currently available in the "
            "Streamlit session. Analyses that have not been run are not "
            "silently assumed to be absent from the study; they are listed "
            "explicitly below as NOT RUN / NOT AVAILABLE.\n\n"

            "SESSION RESULT STATUS\n"
            "---------------------\n"
            f"Atlas network: {atlas_status}\n"
            f"Experimental v3.1 assessment: {experimental_status}\n"
            f"Legacy benchmark (v1-v2d): {legacy_status}\n"
            f"Benchmark Level 1 — Hard Structural Decoys: {level1_status}\n"
            f"Benchmark Level 2 — Biosynthetic Adversarial Decoys / v3.1: {level2_status}\n"
            f"Prospective Holdout Evaluation: {prospective_status}\n"
            f"v3.1 failure diagnostics: {failure_diagnostics_status}\n\n"

            "STATUS INTERPRETATION\n"
            "---------------------\n"
            "INCLUDED = corresponding result files are present in this ZIP.\n"
            "NOT RUN / NOT AVAILABLE = that analysis was not available in the "
            "current Streamlit session when the ZIP was created.\n"
            "NOT GENERATED = the analysis was available, but no separate "
            "diagnostic file was generated for this session.\n\n"

            "Experimental node terminology\n"
            "-----------------------------\n"
            "- Detected in study\n"
            "- Curated pathway context\n"
            "- Candidate (structural and/or biosynthetic)\n\n"

            "Experimental v3.1 states\n"
            "------------------------\n"
            "- Biosynthetically supported\n"
            "- Plausible\n"
            "- Ambiguous\n"
            "- Biosynthetically unsupported / suspicious\n\n"

            "FILES INCLUDED\n"
            "--------------\n- "
            + "\n- ".join(available)
            + "\n"
        )
        zf.writestr("README.txt", manifest.encode("utf-8"))

    return buffer.getvalue()


BENCHMARK_EXPORT_STATE_KEYS = [
    "benchmark_results", "benchmark_v2a_results", "benchmark_v2b_results",
    "benchmark_v2c_results", "benchmark_v2d_results", "benchmark_settings",
    "v3_benchmark_trials", "v3_benchmark_candidates", "v3_benchmark_summary",
    "v3_benchmark_settings", "v3_l2_trials_df", "v3_l2_candidates",
    "v3_l2_type_summary", "v3_l2_summary", "v3_l2_settings",
    "prospective_holdout_results", "prospective_holdout_summary",
    "prospective_holdout_tier_summary", "prospective_holdout_settings",
]

COMPLETE_EXPORT_STATE_KEYS = BENCHMARK_EXPORT_STATE_KEYS + [
    "candidate_prioritization", "experimental_v31_results",
    "experimental_v31_summary", "experimental_v31_diagnostics",
    "experimental_v31_review", "experimental_identity_reconciliation",
    "experimental_unsupported_coverage_audit",
    "experimental_unsupported_coverage_audit_summary",
    "experimental_biosynthetic_assessability",
    "experimental_biosynthetic_assessability_summary",
    "experimental_v31_module_evidence", "experimental_validation_audit",
    "experimental_validation_confusion", "experimental_validation_audit_summary",
    "experimental_validation_set_v2", "experimental_validation_set_v2_final_review",
    "experimental_validation_set_v2_final_summary",
    "experimental_direct_anchor_vs_current_state",
    "experimental_direct_anchor_vs_expected_v2",
]


def get_benchmark_results_zip_snapshot() -> bytes:
    """Build the benchmark ZIP only when stored benchmark results have changed."""
    signature = _session_object_signature(BENCHMARK_EXPORT_STATE_KEYS)
    if st.session_state.get("_benchmark_zip_snapshot_signature") != signature:
        st.session_state["_benchmark_zip_snapshot_bytes"] = build_benchmark_results_zip()
        st.session_state["_benchmark_zip_snapshot_signature"] = signature
    return st.session_state.get("_benchmark_zip_snapshot_bytes", b"")


def get_complete_results_zip_snapshot(
    graph: nx.DiGraph,
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    html: str,
    matched: pd.DataFrame,
    unmatched: pd.DataFrame,
    resolved: pd.DataFrame,
) -> bytes:
    """Build the complete ZIP only when the current stored analysis changes."""
    signature = (
        id(graph), id(nodes), id(edges), id(html), id(matched), id(unmatched), id(resolved),
        _session_object_signature(COMPLETE_EXPORT_STATE_KEYS),
    )
    if st.session_state.get("_complete_zip_snapshot_signature") != signature:
        st.session_state["_complete_zip_snapshot_bytes"] = build_complete_results_zip(
            graph=graph, nodes=nodes, edges=edges, html=html,
            matched=matched, unmatched=unmatched, resolved=resolved,
        )
        st.session_state["_complete_zip_snapshot_signature"] = signature
    return st.session_state.get("_complete_zip_snapshot_bytes", b"")



# =========================================================
# MASSQL PRECURSOR-SEARCH EXPORTS
# =========================================================
PROTON_MASS = 1.007276466621
POSITIVE_ADDUCTS = {
    "[M+H]+": PROTON_MASS,
    "[M+Na]+": 22.989218,
    "[M+NH4]+": 18.033823,
    "[M+K]+": 38.963158,
}

def build_candidate_massql_tables(
    candidate_prioritization: pd.DataFrame,
    nodes: pd.DataFrame,
    tolerance_ppm: float = 10.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build one precursor-level MassQL query per prioritized candidate.

    Positive mode combines common singly charged adducts with OR. Negative
    mode uses [M-H]-. Queries are intended as candidate-directed MS2
    precursor searches; they do not add fragment-ion evidence.
    """
    if candidate_prioritization is None or candidate_prioritization.empty:
        return pd.DataFrame(), pd.DataFrame()

    ranking = candidate_prioritization.copy()
    node_cols = [
        c for c in ["record_id", "exact_mass", "formula", "smiles", "inchikey", "label"]
        if c in nodes.columns
    ]
    if "record_id" not in node_cols:
        return pd.DataFrame(), pd.DataFrame()

    identity = nodes[node_cols].drop_duplicates(subset=["record_id"], keep="first")
    for col in ["exact_mass", "formula", "smiles", "inchikey", "label"]:
        if col in ranking.columns and col in identity.columns:
            identity = identity.drop(columns=[col])
    work = ranking.merge(identity, on="record_id", how="left")

    if "exact_mass" not in work.columns:
        return pd.DataFrame(), pd.DataFrame()
    work["exact_mass"] = pd.to_numeric(work["exact_mass"], errors="coerce")
    work = work.loc[work["exact_mass"].notna() & work["exact_mass"].gt(0)].copy()
    if work.empty:
        return pd.DataFrame(), pd.DataFrame()

    if "name" not in work.columns:
        work["name"] = work.get("label", "")
    if "candidate_priority_rank" not in work.columns:
        work["candidate_priority_rank"] = range(1, len(work) + 1)

    ppm = float(tolerance_ppm)
    positive_rows = []
    negative_rows = []
    for _, row in work.sort_values("candidate_priority_rank").iterrows():
        neutral = float(row["exact_mass"])
        base = {
            "candidate_priority_rank": int(row["candidate_priority_rank"]),
            "name": str(row.get("name", "") or row.get("label", "")),
            "record_id": str(row.get("record_id", "")),
            "inchikey": str(row.get("inchikey", "")),
            "formula": str(row.get("formula", "")),
            "exact_mass": neutral,
            "candidate_priority_score": row.get("candidate_priority_score", np.nan),
        }

        adduct_mz = {name: neutral + delta for name, delta in POSITIVE_ADDUCTS.items()}
        mz_values = " OR ".join(
            f"{mz:.5f}" for mz in adduct_mz.values()
        )
        positive_rows.append({
            **base,
            **{f"mz_{name}": mz for name, mz in adduct_mz.items()},
            "massql_query": (
                "QUERY scaninfo(MS2DATA) WHERE "
                f"MS2PREC=({mz_values}):TOLERANCEPPM={ppm:g}"
            ),
        })

        negative_mz = neutral - PROTON_MASS
        negative_rows.append({
            **base,
            "mz_[M-H]-": negative_mz,
            "massql_query": (
                "QUERY scaninfo(MS2DATA) WHERE "
                f"MS2PREC={negative_mz:.5f}:TOLERANCEPPM={ppm:g}"
            ),
        })

    return pd.DataFrame(positive_rows), pd.DataFrame(negative_rows)

# =========================================================
# GENERAL UTILITIES
# =========================================================
def clean_column_name(value: Any) -> str:
    text = str(value).strip()
    normalized = re.sub(r"[\s\-./]+", "_", text).lower()
    normalized = re.sub(r"_+", "_", normalized).strip("_")
    return COLUMN_ALIASES.get(normalized, COLUMN_ALIASES.get(text, normalized))


def first_nonempty(series: pd.Series) -> Any:
    for value in series:
        if pd.isna(value):
            continue
        if isinstance(value, str) and not value.strip():
            continue
        return value
    return ""


def merge_duplicate_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Merge duplicate column names row-wise, preserving the first non-empty value."""
    if df.columns.is_unique:
        return df.copy()

    merged: dict[str, pd.Series] = {}
    for name in pd.unique(df.columns):
        block = df.loc[:, df.columns == name]
        if block.shape[1] == 1:
            merged[str(name)] = block.iloc[:, 0]
        else:
            cleaned = block.replace(r"^\s*$", np.nan, regex=True)
            merged[str(name)] = cleaned.bfill(axis=1).iloc[:, 0]
    return pd.DataFrame(merged, index=df.index)


def ensure_unique_ids(values: pd.Series) -> pd.Series:
    counts: dict[str, int] = {}
    output: list[str] = []
    for i, raw in enumerate(values.fillna(""), start=1):
        base = str(raw).strip() or f"CMPD_{i}"
        counts[base] = counts.get(base, 0) + 1
        output.append(base if counts[base] == 1 else f"{base}__{counts[base]}")
    return pd.Series(output, index=values.index, dtype="string")


def split_pipe_values(value: Any) -> list[str]:
    raw = str(value or "").strip()
    if not raw or raw.lower() == "nan":
        return []
    return [part.strip() for part in raw.split("|") if part.strip()]


def plantcyc_class_from_types(value: Any) -> str:
    """Use the first informative PlantCyc TYPES parent as a class label."""
    values = split_pipe_values(value)
    if not values:
        return ""

    generic = {
        "compounds",
        "chemical-compounds",
        "biological-roles",
        "acceptors",
        "donors",
    }
    for item in values:
        if item.casefold() not in generic:
            return item.replace("-", " ")

    # If every PlantCyc parent is generic (for example "Compounds"),
    # classification is genuinely unknown. Do not manufacture a class.
    return ""


def infer_broad_superclass(
    types_value: Any,
    pathway_value: Any = "",
    name_value: Any = "",
) -> str:
    """
    Infer a broad Atlas superclass from PlantCyc TYPES/pathway text.

    This is explicitly a convenience classification and is not represented
    as an original PlantCyc superclass annotation.
    """
    blob = " ".join(
        [str(types_value or ""), str(pathway_value or ""), str(name_value or "")]
    ).casefold()

    rules = [
        ("Flavonoids", [
            "flavono", "flavan", "anthocyan", "chalcone",
            "isoflav", "pterocarp", "aurone",
        ]),
        ("Phenylpropanoids and polyketides", [
            "phenylprop", "lignan", "stilbene", "coumarin",
            "polyket", "gallotanin", "gallotannin", "tannin",
            "benzoate", "cinnam",
        ]),
        ("Terpenoids", [
            "terpene", "terpenoid", "diterp", "sesquiterp",
            "monoterp", "triterp", "gibberellin", "carotenoid",
            "sterol", "saponin", "isopren",
        ]),
        ("Alkaloids and nitrogen-containing specialized metabolites", [
            "alkaloid", "pyridine", "phytosiderophore",
        ]),
        ("Amino acids and derivatives", [
            "amino-acid", "amino acid", "peptide", "tryptophan",
            "arginine", "phenylalanine", "tyrosine",
        ]),
        ("Carbohydrates and glycoconjugates", [
            "sugar", "glucose", "glycan", "oligosacchar",
            "polysacchar", "glucoside", "glycoside",
            "rhamnose", "mannose", "galactose",
        ]),
        ("Lipids and fatty-acid derivatives", [
            "fatty-acid", "fatty acid", "lipid", "acyl",
            "phospholipid", "glycerolipid",
        ]),
        ("Nucleotides and nucleosides", [
            "nucleotide", "nucleoside", "adenos", "guanos",
            "urid", "cytid",
        ]),
        ("Cofactors and vitamins", [
            "cofactor", "vitamin", "pyridox", "flavin",
            "thiamin", "biotin", "folate",
        ]),
        ("Organic acids and derivatives", [
            "carboxylate", "carboxylic", "oxo-acid", "oxo acid",
            "dicarboxylate", "formate", "glyoxylate",
        ]),
    ]

    for superclass, keywords in rules:
        if any(keyword in blob for keyword in keywords):
            return superclass
    return ""


def enrich_plantcyc_classification(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fill missing PlantCyc class/superclass while preserving provenance.

    Existing classifications are never overwritten.
    """
    out = df.copy()

    if "types" not in out.columns:
        out["types"] = ""
    if "classification_source" not in out.columns:
        out["classification_source"] = ""

    source = (
        out["source_database"].fillna("").astype(str)
        if "source_database" in out.columns
        else pd.Series("", index=out.index, dtype="string")
    )
    is_plantcyc = source.str.casefold().eq("plantcyc")

    missing_class = out["class"].fillna("").astype(str).str.strip().eq("")
    for idx in out.index[is_plantcyc & missing_class]:
        value = plantcyc_class_from_types(out.at[idx, "types"])
        if value:
            out.at[idx, "class"] = value
            out.at[idx, "classification_source"] = "PlantCyc TYPES"

    missing_super = out["superclass"].fillna("").astype(str).str.strip().eq("")
    for idx in out.index[is_plantcyc & missing_super]:
        value = infer_broad_superclass(
            out.at[idx, "types"],
            out.at[idx, "pathway"] if "pathway" in out.columns else "",
            out.at[idx, "name"],
        )
        if value:
            out.at[idx, "superclass"] = value
            current = str(out.at[idx, "classification_source"]).strip()
            tag = "Atlas heuristic from PlantCyc TYPES/pathway"
            out.at[idx, "classification_source"] = (
                f"{current}|{tag}" if current else tag
            )

    return out



def valid_standard_inchikey_for_identity(value: Any) -> str:
    raw = str(value or "").strip().upper()
    if raw.startswith("INCHIKEY="):
        raw = raw.split("=", 1)[1]
    parts = raw.split("-")
    if len(parts) == 3 and len(parts[0]) == 14 and len(parts[1]) == 10 and len(parts[2]) == 1:
        return raw
    return ""


def inchikey_without_protonation(value: Any) -> str:
    """First two InChIKey blocks: stereo/isotope-sensitive, protonation-insensitive."""
    key = valid_standard_inchikey_for_identity(value)
    if not key:
        # Builder keys are already stored as the first two blocks.
        raw = str(value or "").strip().upper()
        parts = raw.split("-")
        if len(parts) == 2 and len(parts[0]) == 14 and len(parts[1]) == 10:
            return raw
        return ""
    parts = key.split("-")
    return f"{parts[0]}-{parts[1]}"


def compute_bpm_identity(smiles: Any = "", inchikey: Any = "") -> tuple[str, str, str]:
    """
    Compute BPM identity efficiently and conservatively.

    FAST PATH: when a valid source InChIKey is available, derive the strict
    protonation-insensitive identity directly from its first two blocks. This
    preserves stereochemistry/isotopes and avoids expensive RDKit standardization
    for large databases such as LOTUS. The broad key is deliberately set equal
    to the strict key in this fast path; tautomer broadening is not required for
    routine PlantCyc/LOTUS reconciliation and should never delay app startup.

    RDKit standardization is used only when no valid source InChIKey is available.
    """
    fallback = inchikey_without_protonation(inchikey)
    if fallback:
        return fallback, fallback, "source_inchikey_fastpath"

    raw = str(smiles or "").strip()
    if raw and not is_generic_or_unsupported_smiles(raw):
        try:
            mol = Chem.MolFromSmiles(raw, sanitize=True)
            if mol is not None:
                parent = rdMolStandardize.Cleanup(mol)
                parent = rdMolStandardize.FragmentParent(parent)
                try:
                    parent = rdMolStandardize.Reionizer().reionize(parent)
                except Exception:
                    pass
                parent = rdMolStandardize.Uncharger().uncharge(parent)
                rebuilt = Chem.MolFromSmiles(
                    Chem.MolToSmiles(parent, canonical=True, isomericSmiles=True),
                    sanitize=True,
                )
                if rebuilt is not None:
                    parent = rebuilt
                parent_inchi = Chem.MolToInchi(parent)
                parent_ikey = Chem.InchiToInchiKey(parent_inchi) if parent_inchi else ""
                strict = inchikey_without_protonation(parent_ikey) or parent_ikey
                if strict:
                    # Keep broad conservative here as well. Broad tautomer matching
                    # is not used as a primary identity rule in the app.
                    return strict, strict, "normalized_structure_no_source_inchikey"
        except Exception:
            pass

    return "", "", ""


def add_bpm_identity_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing BPM identity keys without overwriting builder-provided keys."""
    out = df.copy()
    for col in ["chemical_identity_key", "chemical_identity_key_broad", "identity_match_basis"]:
        if col not in out.columns:
            out[col] = ""
        out[col] = out[col].fillna("").astype(str).str.strip()

    for idx in out.index:
        strict_existing = inchikey_without_protonation(out.at[idx, "chemical_identity_key"])
        if not strict_existing:
            raw_existing = str(out.at[idx, "chemical_identity_key"] or "").strip().upper()
            if raw_existing:
                strict_existing = raw_existing
        broad_existing = str(out.at[idx, "chemical_identity_key_broad"] or "").strip().upper()

        if strict_existing and broad_existing:
            out.at[idx, "chemical_identity_key"] = strict_existing
            out.at[idx, "chemical_identity_key_broad"] = broad_existing
            if not out.at[idx, "identity_match_basis"]:
                out.at[idx, "identity_match_basis"] = "database_provided"
            continue

        strict, broad, basis = compute_bpm_identity(
            out.at[idx, "smiles"] if "smiles" in out.columns else "",
            out.at[idx, "inchikey"] if "inchikey" in out.columns else "",
        )
        if strict and not strict_existing:
            out.at[idx, "chemical_identity_key"] = strict
        elif strict_existing:
            out.at[idx, "chemical_identity_key"] = strict_existing
        if broad and not broad_existing:
            out.at[idx, "chemical_identity_key_broad"] = broad
        elif broad_existing:
            out.at[idx, "chemical_identity_key_broad"] = broad_existing
        if basis and not out.at[idx, "identity_match_basis"]:
            out.at[idx, "identity_match_basis"] = basis
    return out


def split_alias_identifiers(value: Any) -> list[str]:
    raw = str(value or "").strip()
    if not raw or raw.casefold() == "nan":
        return []
    return [x.strip() for x in re.split(r"[|;]", raw) if x.strip()]


def append_unique_pipe(existing: Any, incoming: Any) -> str:
    values = []
    seen = set()
    for raw in [existing, incoming]:
        for item in split_alias_identifiers(raw):
            key = item.casefold()
            if key not in seen:
                seen.add(key)
                values.append(item)
    return "|".join(values)

def normalize_compound_table(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [clean_column_name(c) for c in out.columns]
    out = merge_duplicate_columns(out)

    for column in CORE_COLUMNS:
        if column not in out.columns:
            out[column] = ""

    for column in CORE_COLUMNS:
        out[column] = out[column].fillna("").astype(str).str.strip()

    empty_record = out["record_id"].eq("")
    for fallback in ["lotus_id", "inchikey", "name"]:
        use = empty_record & out[fallback].ne("")
        out.loc[use, "record_id"] = out.loc[use, fallback]
        empty_record = out["record_id"].eq("")

    out.loc[empty_record, "record_id"] = [
        f"CMPD_{i + 1}" for i in out.index[empty_record]
    ]
    out["record_id"] = ensure_unique_ids(out["record_id"])
    out = enrich_plantcyc_classification(out)
    out = add_bpm_identity_columns(out)
    return out


FEATURE_ID_COLUMN_PRIORITY = [
    ("feature_id", "feature_id"),
    ("featureid", "featureID"),
    ("clusterid", "clusterID"),
    ("cluster_id", "cluster_id"),
    ("#scan#", "#Scan#"),
    ("scan", "scan"),
    ("scan_number", "scan_number"),
    ("row_id", "row_id"),
    ("rowid", "row ID"),
    ("filescanuniqueid", "FileScanUniqueID"),
    ("spectrumid", "SpectrumID"),
]


def derive_inchikey_from_smiles(value: Any) -> tuple[str, str]:
    """Return canonical isomeric SMILES and a full InChIKey derived from SMILES."""
    raw = str(value or "").strip()
    if not raw or is_generic_or_unsupported_smiles(raw):
        return "", ""
    try:
        mol = Chem.MolFromSmiles(raw, sanitize=True)
        if mol is None:
            return "", ""
        canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        inchi = Chem.MolToInchi(mol)
        ikey = Chem.InchiToInchiKey(inchi) if inchi else ""
        return canonical, ikey
    except Exception:
        return "", ""


def _pick_study_feature_id(raw_df: pd.DataFrame) -> tuple[pd.Series, str]:
    """Choose one experimental feature identifier without discarding any source columns."""
    if raw_df is None or raw_df.empty:
        return pd.Series(dtype="string"), "annotation_row"

    normalized_to_original: dict[str, str] = {}
    for original in raw_df.columns:
        normalized = clean_column_name(original)
        normalized_to_original.setdefault(normalized, str(original))

    for normalized, display_name in FEATURE_ID_COLUMN_PRIORITY:
        original = normalized_to_original.get(normalized)
        if original is None:
            continue
        values = raw_df[original].fillna("").astype(str).str.strip()
        if values.ne("").any():
            # Keep the exact source header when possible (e.g. #Scan# / clusterID).
            return values, str(original) or display_name

    return pd.Series(
        [str(i + 1) for i in range(len(raw_df))],
        index=raw_df.index,
        dtype="string",
    ), "annotation_row"


def normalize_annotation_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize study annotations while preserving feature-level observations.

    Experimental identity is deliberately kept separate from chemical identity:
    every input row remains one feature, while SMILES/InChIKey are used to resolve
    the chemical structure represented by that feature.
    """
    raw = df.copy()
    feature_values, feature_source = _pick_study_feature_id(raw)

    out = raw.copy()
    out.columns = [clean_column_name(c) for c in out.columns]
    out = merge_duplicate_columns(out)

    for column in MATCH_COLUMNS:
        if column not in out.columns:
            out[column] = ""
        out[column] = out[column].fillna("").astype(str).str.strip()

    # Preserve the original annotation structure and derive an auditable full
    # InChIKey when SMILES is available. SMILES-derived identity takes priority
    # over Compound_Name and over a missing/less useful textual identifier.
    out["study_feature_id"] = feature_values.reindex(out.index).fillna("").astype(str).str.strip()
    out["study_feature_id_source"] = feature_source
    out["study_annotation_row"] = [int(i) + 1 for i in range(len(out))]
    out["study_smiles_original"] = out["smiles"].copy()
    out["study_inchikey_original"] = out["inchikey"].copy()
    out["derived_inchikey"] = ""
    out["normalized_smiles"] = ""
    out["study_identity_input"] = ""

    for idx in out.index:
        raw_smiles = str(out.at[idx, "smiles"] or "").strip()
        if raw_smiles:
            canonical, derived_ikey = derive_inchikey_from_smiles(raw_smiles)
            if canonical:
                out.at[idx, "normalized_smiles"] = canonical
                out.at[idx, "derived_inchikey"] = derived_ikey
                out.at[idx, "study_identity_input"] = "smiles"

                # Force BPM identity to be calculated from the structure itself.
                strict, broad, basis = compute_bpm_identity(canonical, "")
                if strict:
                    out.at[idx, "chemical_identity_key"] = strict
                    out.at[idx, "chemical_identity_key_broad"] = broad
                    out.at[idx, "identity_match_basis"] = basis or "smiles_derived_identity"
                # Keep a supplied InChIKey untouched; fill it only when absent.
                if derived_ikey and not str(out.at[idx, "inchikey"]).strip():
                    out.at[idx, "inchikey"] = derived_ikey
                continue

        if str(out.at[idx, "inchikey"] or "").strip():
            out.at[idx, "study_identity_input"] = "inchikey"
        elif str(out.at[idx, "lotus_id"] or "").strip():
            out.at[idx, "study_identity_input"] = "lotus_id"
        elif str(out.at[idx, "name"] or "").strip():
            out.at[idx, "study_identity_input"] = "name_fallback"

    out = add_bpm_identity_columns(out)

    # Feature node IDs are unique even when a source feature identifier is
    # repeated accidentally across files. No input feature is collapsed.
    bases = []
    for idx, row in out.iterrows():
        source = str(row.get("study_feature_id_source", "feature")).strip() or "feature"
        fid = str(row.get("study_feature_id", "")).strip() or str(idx + 1)
        source_safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", source).strip("_") or "feature"
        fid_safe = re.sub(r"[^A-Za-z0-9_.:-]+", "_", fid).strip("_") or str(idx + 1)
        bases.append(f"FEATURE::{source_safe}::{fid_safe}")
    out["study_feature_node_id"] = ensure_unique_ids(pd.Series(bases, index=out.index))
    return out


def normalize_edge_table(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [clean_column_name(c) for c in out.columns]
    out = merge_duplicate_columns(out)

    defaults = {
        "source": "",
        "target": "",
        "reaction": "biosynthetic reaction",
        "enzyme": "",
        "pathway": "",
        "evidence": "curated",
        "confidence": 1.0,
        "directed": True,
    }
    for col, default in defaults.items():
        if col not in out.columns:
            out[col] = default

    out["source"] = out["source"].fillna("").astype(str).str.strip()
    out["target"] = out["target"].fillna("").astype(str).str.strip()
    for col in ["reaction", "enzyme", "pathway", "evidence"]:
        out[col] = out[col].fillna("").astype(str).str.strip()

    out["confidence"] = pd.to_numeric(out["confidence"], errors="coerce").fillna(1.0).clip(0, 1)
    out["directed"] = (
        out["directed"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map({"true": True, "1": True, "yes": True, "y": True, "false": False, "0": False, "no": False, "n": False})
        .fillna(True)
        .astype(bool)
    )
    return out.loc[out["source"].ne("") & out["target"].ne("")].reset_index(drop=True)


def read_table(data: bytes, filename: str, max_rows: int | None = None) -> pd.DataFrame:
    suffix = Path(filename).suffix.lower()
    bio = io.BytesIO(data)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(bio, nrows=max_rows)
    if suffix == ".tsv":
        return pd.read_csv(bio, sep="\t", nrows=max_rows, low_memory=False)
    return pd.read_csv(bio, nrows=max_rows, low_memory=False)


def locate_default_database() -> Path | None:
    for candidate in DEFAULT_DB_CANDIDATES:
        if candidate.exists():
            return candidate
    matches = sorted(APP_DIR.glob("LOTUS*.csv"))
    return matches[0] if matches else None


def plantcyc_database_status() -> tuple[bool, list[str]]:
    required = {
        "atlas_compounds.csv": PLANTCYC_COMPOUNDS,
        "atlas_curated_edges.csv": PLANTCYC_CURATED_EDGES,
    }
    missing = [name for name, path in required.items() if not path.exists()]
    return len(missing) == 0, missing


def file_signature(path: Path) -> tuple[int, int]:
    """Return size and mtime so cache changes only when the file changes."""
    stat = path.stat()
    return int(stat.st_size), int(stat.st_mtime_ns)


@st.cache_data(show_spinner="Loading PlantCyc knowledge base…")
def load_plantcyc_knowledge_base(
    compounds_path: str,
    edges_path: str,
    compounds_signature: tuple[int, int],
    edges_signature: tuple[int, int],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    # Signatures are intentionally part of the cache key.
    _ = compounds_signature, edges_signature
    compounds = load_compounds_from_path(compounds_path, None)
    edges = load_edges_from_path(edges_path)
    return compounds, edges


def nonempty_count(df: pd.DataFrame, column: str) -> int:
    if column not in df.columns:
        return 0
    selected = df.loc[:, column]
    if isinstance(selected, pd.DataFrame):
        selected = selected.replace(r"^\s*$", np.nan, regex=True).bfill(axis=1).iloc[:, 0]
    return int(selected.fillna("").astype(str).str.strip().ne("").sum())


def safe_float(value: Any, default: float = 0.0) -> float:
    try:
        parsed = float(value)
        return parsed if np.isfinite(parsed) else default
    except (TypeError, ValueError):
        return default


# =========================================================
# CACHED LOADERS AND CHEMISTRY
# =========================================================
@st.cache_data(show_spinner=False)
def load_compounds_from_bytes(data: bytes, filename: str, max_rows: int | None) -> pd.DataFrame:
    return normalize_compound_table(read_table(data, filename, max_rows))


@st.cache_data(show_spinner=False)
def load_annotations_from_bytes(data: bytes, filename: str) -> pd.DataFrame:
    return normalize_annotation_table(read_table(data, filename))


@st.cache_data(show_spinner=False)
def load_edges_from_bytes(data: bytes, filename: str) -> pd.DataFrame:
    return normalize_edge_table(read_table(data, filename))


@st.cache_data(show_spinner=False)
def load_compounds_from_path(path: str, max_rows: int | None) -> pd.DataFrame:
    return normalize_compound_table(pd.read_csv(path, nrows=max_rows, low_memory=False))


@st.cache_data(show_spinner=False)
def load_edges_from_path(path: str) -> pd.DataFrame:
    return normalize_edge_table(pd.read_csv(path, low_memory=False))


@st.cache_data(show_spinner=False)
def load_expansion_from_path_cached(
    path: str,
    max_rows: int | None,
    signature: tuple[int, int],
) -> pd.DataFrame:
    # signature participates in the cache key and invalidates the cache
    # automatically when a local database file is replaced.
    _ = signature
    return load_compounds_from_path(path, max_rows)


def _annotation_identifier_sets(annotations: pd.DataFrame) -> dict[str, set[str]]:
    """Exact identifiers requested by the current study annotation table."""
    out: dict[str, set[str]] = {
        "inchikey": set(),
        "lotus_id": set(),
        "smiles": set(),
        "name": set(),
    }
    if annotations is None or annotations.empty:
        return out

    for col in out:
        if col not in annotations.columns:
            continue
        values = annotations[col].fillna("").astype(str).str.strip()
        values = values.loc[values.ne("")]
        if col in {"inchikey", "lotus_id"}:
            out[col] = {v.upper() for v in values}
        elif col == "name":
            out[col] = {v.casefold() for v in values}
        else:
            out[col] = set(values)
    return out


def _select_targeted_expansion_rows(
    frame: pd.DataFrame,
    targets: dict[str, set[str]],
) -> pd.DataFrame:
    """Select rows matching any exact study identifier without fuzzy matching."""
    if frame is None or frame.empty:
        return pd.DataFrame()

    work = frame.copy()
    work.columns = [clean_column_name(c) for c in work.columns]
    work = merge_duplicate_columns(work)

    mask = pd.Series(False, index=work.index)
    for col, wanted in targets.items():
        if not wanted or col not in work.columns:
            continue
        values = work[col].fillna("").astype(str).str.strip()
        if col in {"inchikey", "lotus_id"}:
            mask |= values.str.upper().isin(wanted)
        elif col == "name":
            mask |= values.str.casefold().isin(wanted)
        else:
            mask |= values.isin(wanted)

    return work.loc[mask].copy()


@st.cache_data(show_spinner=False)
def load_targeted_expansion_matches_from_path(
    path: str,
    annotations_json: str,
    signature: tuple[int, int],
) -> pd.DataFrame:
    """
    Recover exact study compounds from the FULL local expansion CSV.

    This is deliberately separate from the user-selected 25k/50k/100k
    structural-neighborhood subset. It prevents a known LOTUS/InChIKey study
    annotation from becoming "unmatched" merely because its row lies outside
    the prototype slice.
    """
    _ = signature
    annotations = pd.read_json(io.StringIO(annotations_json), orient="split")
    targets = _annotation_identifier_sets(annotations)
    if not any(targets.values()):
        return pd.DataFrame()

    hits: list[pd.DataFrame] = []
    suffix = Path(path).suffix.lower()

    if suffix == ".csv":
        iterator = pd.read_csv(path, chunksize=50_000, low_memory=False)
    elif suffix == ".tsv":
        iterator = pd.read_csv(path, sep="\t", chunksize=50_000, low_memory=False)
    else:
        whole = read_table(Path(path).read_bytes(), Path(path).name)
        selected = _select_targeted_expansion_rows(whole, targets)
        return normalize_compound_table(selected) if not selected.empty else pd.DataFrame()

    for chunk in iterator:
        selected = _select_targeted_expansion_rows(chunk, targets)
        if not selected.empty:
            hits.append(selected)

    if not hits:
        return pd.DataFrame()
    return normalize_compound_table(
        pd.concat(hits, ignore_index=True, sort=False)
    )


@st.cache_data(show_spinner=False)
def load_targeted_expansion_matches_from_bytes(
    data: bytes,
    filename: str,
    annotations_json: str,
) -> pd.DataFrame:
    """Exact full-file recovery for an uploaded expansion table."""
    annotations = pd.read_json(io.StringIO(annotations_json), orient="split")
    targets = _annotation_identifier_sets(annotations)
    if not any(targets.values()):
        return pd.DataFrame()

    suffix = Path(filename).suffix.lower()
    hits: list[pd.DataFrame] = []

    if suffix in {".csv", ".tsv"}:
        sep = "\t" if suffix == ".tsv" else ","
        iterator = pd.read_csv(
            io.BytesIO(data),
            sep=sep,
            chunksize=50_000,
            low_memory=False,
        )
        for chunk in iterator:
            selected = _select_targeted_expansion_rows(chunk, targets)
            if not selected.empty:
                hits.append(selected)
    else:
        whole = read_table(data, filename)
        selected = _select_targeted_expansion_rows(whole, targets)
        if not selected.empty:
            hits.append(selected)

    if not hits:
        return pd.DataFrame()
    return normalize_compound_table(
        pd.concat(hits, ignore_index=True, sort=False)
    )


def augment_compounds_with_targeted_expansion(
    compounds: pd.DataFrame,
    targeted: pd.DataFrame,
) -> pd.DataFrame:
    """
    Recover exact study records from the full expansion database.

    Exact InChIKey is preferred. Canonical identity is used only when unique in
    the current Atlas chemical space. Ambiguous identity groups are retained
    explicitly rather than silently mapped to the first matching PlantCyc row.
    """
    if targeted is None or targeted.empty:
        return compounds

    base = add_bpm_identity_columns(compounds.copy())
    extra = add_bpm_identity_columns(targeted.copy())

    alias_cols = [
        "equivalent_lotus_ids", "equivalent_expansion_record_ids",
        "equivalent_names", "equivalent_inchikeys", "identity_sources",
        "identity_reconciliation_basis", "identity_reconciliation_status",
    ]
    for col in alias_cols:
        if col not in base.columns:
            base[col] = ""
        if col not in extra.columns:
            extra[col] = ""

    ikey_hits: dict[str, list[int]] = defaultdict(list)
    identity_hits: dict[str, list[int]] = defaultdict(list)
    lotus_hits: dict[str, list[int]] = defaultdict(list)

    for idx, row in base.iterrows():
        ikey = str(row.get("inchikey", "") or "").strip().upper()
        if ikey:
            ikey_hits[ikey].append(idx)
        for alias in split_alias_identifiers(row.get("equivalent_inchikeys", "")):
            ikey_hits[alias.upper()].append(idx)

        identity = str(row.get("chemical_identity_key", "") or "").strip().upper()
        if identity:
            identity_hits[identity].append(idx)

        lotus = str(row.get("lotus_id", "") or "").strip().upper()
        if lotus:
            lotus_hits[lotus].append(idx)
        for alias in split_alias_identifiers(row.get("equivalent_lotus_ids", "")):
            lotus_hits[alias.upper()].append(idx)

    def unique_map(hits):
        return {
            key: positions[0]
            for key, positions in hits.items()
            if len(set(positions)) == 1
        }

    unique_ikey = unique_map(ikey_hits)
    unique_identity = unique_map(identity_hits)
    unique_lotus = unique_map(lotus_hits)
    ambiguous_identity = {
        key for key, positions in identity_hits.items()
        if len(set(positions)) > 1
    }

    append_rows = []
    for _, row in extra.iterrows():
        identity = str(row.get("chemical_identity_key", "") or "").strip().upper()
        ikey = str(row.get("inchikey", "") or "").strip().upper()
        lotus = str(row.get("lotus_id", "") or "").strip().upper()

        base_idx = None
        basis = ""

        if ikey and ikey in unique_ikey:
            base_idx = unique_ikey[ikey]
            basis = "exact_inchikey"
        elif identity and identity in unique_identity:
            base_idx = unique_identity[identity]
            basis = "unique_chemical_identity_key"
        elif lotus and lotus in unique_lotus:
            base_idx = unique_lotus[lotus]
            basis = "exact_lotus_id"

        if base_idx is None:
            item = row.to_dict()
            item["identity_reconciliation_status"] = (
                "ambiguous_plantcyc_identity_group"
                if identity and identity in ambiguous_identity
                else "not_reconciled"
            )
            append_rows.append(item)
            continue

        base.at[base_idx, "equivalent_lotus_ids"] = append_unique_pipe(
            base.at[base_idx, "equivalent_lotus_ids"], row.get("lotus_id", "")
        )
        base.at[base_idx, "equivalent_expansion_record_ids"] = append_unique_pipe(
            base.at[base_idx, "equivalent_expansion_record_ids"], row.get("record_id", "")
        )
        base.at[base_idx, "equivalent_names"] = append_unique_pipe(
            base.at[base_idx, "equivalent_names"], row.get("name", "")
        )
        base.at[base_idx, "equivalent_inchikeys"] = append_unique_pipe(
            base.at[base_idx, "equivalent_inchikeys"], row.get("inchikey", "")
        )
        base.at[base_idx, "identity_sources"] = append_unique_pipe(
            base.at[base_idx, "identity_sources"],
            "Expansion database — targeted study recovery",
        )
        base.at[base_idx, "identity_reconciliation_basis"] = append_unique_pipe(
            base.at[base_idx, "identity_reconciliation_basis"], basis
        )
        base.at[base_idx, "identity_reconciliation_status"] = "reconciled"

    if not append_rows:
        return normalize_compound_table(base.reset_index(drop=True))

    append_df = pd.DataFrame(append_rows)
    append_df["database_origin"] = "Expansion database — targeted study recovery"
    append_df["identity_sources"] = append_df["identity_sources"].replace(
        "", "Expansion database — targeted study recovery"
    )

    base_ids = set(base["record_id"].astype(str))
    new_ids = []
    for rid in append_df["record_id"].astype(str):
        candidate = rid
        if candidate in base_ids:
            candidate = f"TARGETED_EXPANSION::{candidate}"
        base_ids.add(candidate)
        new_ids.append(candidate)
    append_df["record_id"] = new_ids

    return normalize_compound_table(
        pd.concat([base, append_df], ignore_index=True, sort=False)
    )


@st.cache_data(show_spinner=False)
def combine_compound_databases(
    plantcyc: pd.DataFrame,
    expansion: pd.DataFrame | None,
) -> pd.DataFrame:
    """
    Merge PlantCyc and expansion space without silently collapsing ambiguous
    PlantCyc identities.

    Resolution hierarchy:
      1. exact source InChIKey -> strongest representation-specific match;
      2. strict BPM chemical_identity_key -> only when it maps to ONE PlantCyc row;
      3. otherwise retain the expansion row as a separate auditable record.

    PlantCyc remains canonical whenever reconciliation is unambiguous. LOTUS
    metadata are preserved as aliases. Exact name alone is deliberately NOT used
    to collapse records because names can hide stereochemical/structural ambiguity.
    """
    core = add_bpm_identity_columns(plantcyc.copy())
    core["database_origin"] = "PlantCyc"

    alias_cols = [
        "equivalent_lotus_ids", "equivalent_expansion_record_ids",
        "equivalent_names", "equivalent_inchikeys", "identity_sources",
        "identity_reconciliation_basis", "identity_reconciliation_status",
    ]
    for col in alias_cols:
        if col not in core.columns:
            core[col] = ""
    core["identity_sources"] = core["identity_sources"].replace("", "PlantCyc")

    if expansion is None or expansion.empty:
        return core.reset_index(drop=True)

    extra = add_bpm_identity_columns(expansion.copy())
    extra["database_origin"] = "Expansion database"

    # Exact source InChIKey should be unique to one PlantCyc representation.
    ikey_hits: dict[str, list[int]] = defaultdict(list)
    identity_hits: dict[str, list[int]] = defaultdict(list)

    for idx, row in core.iterrows():
        ikey = str(row.get("inchikey", "") or "").strip().upper()
        if ikey:
            ikey_hits[ikey].append(idx)

        identity = str(row.get("chemical_identity_key", "") or "").strip().upper()
        if identity:
            identity_hits[identity].append(idx)

    unique_ikey = {
        key: positions[0]
        for key, positions in ikey_hits.items()
        if len(set(positions)) == 1
    }
    unique_identity = {
        key: positions[0]
        for key, positions in identity_hits.items()
        if len(set(positions)) == 1
    }
    ambiguous_identity = {
        key for key, positions in identity_hits.items()
        if len(set(positions)) > 1
    }

    keep_extra = []
    for idx, row in extra.iterrows():
        identity = str(row.get("chemical_identity_key", "") or "").strip().upper()
        ikey = str(row.get("inchikey", "") or "").strip().upper()

        core_idx = None
        match_basis = ""

        # Strongest evidence first.
        if ikey and ikey in unique_ikey:
            core_idx = unique_ikey[ikey]
            match_basis = "exact_inchikey"
        elif identity and identity in unique_identity:
            core_idx = unique_identity[identity]
            match_basis = "unique_chemical_identity_key"

        if core_idx is None:
            # Keep ambiguous identities explicit instead of picking an arbitrary
            # PlantCyc member. This can later be reviewed using the exported key.
            if identity and identity in ambiguous_identity:
                extra.at[idx, "identity_reconciliation_status"] = "ambiguous_plantcyc_identity_group"
            else:
                extra.at[idx, "identity_reconciliation_status"] = "not_reconciled"
            keep_extra.append(idx)
            continue

        core.at[core_idx, "equivalent_lotus_ids"] = append_unique_pipe(
            core.at[core_idx, "equivalent_lotus_ids"], row.get("lotus_id", "")
        )
        core.at[core_idx, "equivalent_expansion_record_ids"] = append_unique_pipe(
            core.at[core_idx, "equivalent_expansion_record_ids"], row.get("record_id", "")
        )
        core.at[core_idx, "equivalent_names"] = append_unique_pipe(
            core.at[core_idx, "equivalent_names"], row.get("name", "")
        )
        core.at[core_idx, "equivalent_inchikeys"] = append_unique_pipe(
            core.at[core_idx, "equivalent_inchikeys"], row.get("inchikey", "")
        )
        core.at[core_idx, "identity_sources"] = append_unique_pipe(
            core.at[core_idx, "identity_sources"], "Expansion database"
        )
        core.at[core_idx, "identity_reconciliation_basis"] = append_unique_pipe(
            core.at[core_idx, "identity_reconciliation_basis"], match_basis
        )
        core.at[core_idx, "identity_reconciliation_status"] = "reconciled"

    if not keep_extra:
        return normalize_compound_table(core.reset_index(drop=True))

    extra = extra.loc[keep_extra].copy()
    for col in alias_cols:
        if col not in extra.columns:
            extra[col] = ""
    extra["identity_sources"] = extra["identity_sources"].replace("", "Expansion database")

    core_ids = set(core["record_id"].astype(str))
    new_ids = []
    for rid in extra["record_id"].astype(str):
        candidate = rid
        if candidate in core_ids:
            candidate = f"EXPANSION::{candidate}"
        core_ids.add(candidate)
        new_ids.append(candidate)
    extra["record_id"] = new_ids

    return normalize_compound_table(
        pd.concat([core, extra], ignore_index=True, sort=False)
    )


@st.cache_resource(show_spinner="Preparing structures and molecular fingerprints…")
def prepare_chemistry(records_json: str, radius: int, n_bits: int) -> tuple[pd.DataFrame, list[Any]]:
    source = pd.read_json(io.StringIO(records_json), orient="split")
    generator = GetMorganGenerator(radius=radius, fpSize=n_bits)
    records: list[dict[str, Any]] = []
    fingerprints: list[Any] = []

    for _, row in source.iterrows():
        smiles = str(row.get("smiles", "")).strip()
        if is_generic_or_unsupported_smiles(smiles):
            continue
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            continue

        canonical = Chem.MolToSmiles(mol, canonical=True)
        record = row.to_dict()
        record.update(
            {
                "smiles": canonical,
                "formula": rdMolDescriptors.CalcMolFormula(mol),
                "exact_mass": float(Descriptors.ExactMolWt(mol)),
                "molecular_weight": float(Descriptors.MolWt(mol)),
                "heavy_atoms": int(mol.GetNumHeavyAtoms()),
                "ring_count": int(rdMolDescriptors.CalcNumRings(mol)),
            }
        )
        records.append(record)
        fingerprints.append(generator.GetFingerprint(mol))

    return pd.DataFrame(records), fingerprints


# =========================================================
# MATCHING AND NETWORK INFERENCE
# =========================================================

def normalize_chemical_name_for_matching(value: Any) -> str:
    """
    Conservative normalization for experimental annotation matching.

    This is used ONLY as a fallback after exact identifiers/name matching.
    It removes formatting/stereochemical prefixes that commonly differ between
    study annotation tables and PlantCyc/LOTUS names. It does not alter the
    stored compound name or any benchmark logic.
    """
    raw = str(value or "").strip().casefold()
    if not raw or raw == "nan":
        return ""

    replacements = {
        "α": "alpha",
        "β": "beta",
        "γ": "gamma",
        "δ": "delta",
        "′": "'",
        "’": "'",
        "–": "-",
        "—": "-",
    }
    for old, new in replacements.items():
        raw = raw.replace(old, new)

    # Remove common leading stereochemical descriptors only.
    raw = re.sub(
        r"^\s*(?:\\((?:r|s|rs|sr|\\+|-|r,s|s,r)\\)|"
        r"(?:l|d|dl|meso|rac|cis|trans)[-\\s]+)+",
        "",
        raw,
        flags=re.IGNORECASE,
    )

    # Normalize punctuation/whitespace without deleting chemically meaningful text.
    raw = raw.replace("_", " ")
    raw = re.sub(r"[-,/;:]+", " ", raw)
    raw = re.sub(r"[()\\[\\]{}]", " ", raw)
    raw = re.sub(r"\\s+", " ", raw).strip()
    return raw


def build_experimental_name_lookup(
    chemistry: pd.DataFrame,
) -> tuple[dict[str, int], dict[str, int]]:
    """
    Build conservative fallback lookups for experimental Study Annotations.

    Returns:
      normalized_name_lookup: unique normalized primary names
      alias_lookup: unique normalized synonyms/alternative-name fields when
                    such columns are present in the database

    Ambiguous normalized keys are intentionally discarded.
    """
    primary_hits: dict[str, list[int]] = defaultdict(list)
    alias_hits: dict[str, list[int]] = defaultdict(list)

    alias_columns = [
        col
        for col in chemistry.columns
        if str(col).casefold() in {
            "synonym",
            "synonyms",
            "common_name",
            "common_names",
            "systematic_name",
            "alternative_name",
            "alternative_names",
            "aliases",
            "names",
        }
        or "synonym" in str(col).casefold()
    ]

    for pos, row in chemistry.reset_index(drop=True).iterrows():
        key = normalize_chemical_name_for_matching(row.get("name", ""))
        if key:
            primary_hits[key].append(int(pos))

        for col in alias_columns:
            raw = str(row.get(col, "") or "").strip()
            if not raw or raw.casefold() == "nan":
                continue
            # Builder/database synonym fields are commonly pipe/semicolon separated.
            for alias in re.split(r"[|;]", raw):
                alias_key = normalize_chemical_name_for_matching(alias)
                if alias_key:
                    alias_hits[alias_key].append(int(pos))

    primary_unique = {
        key: positions[0]
        for key, positions in primary_hits.items()
        if len(set(positions)) == 1
    }
    alias_unique = {
        key: positions[0]
        for key, positions in alias_hits.items()
        if len(set(positions)) == 1 and key not in primary_hits
    }
    return primary_unique, alias_unique



def build_unique_lookup(db: pd.DataFrame, column: str) -> dict[str, int]:
    """
    Return only identifiers that map to exactly one Atlas row.

    This is essential for canonical chemical identities because more than one
    PlantCyc record can legitimately share the same normalized parent identity.
    Such ambiguous identity groups must not be silently assigned to the first
    row encountered.
    """
    hits: dict[str, list[int]] = defaultdict(list)
    alias_column = {
        "lotus_id": "equivalent_lotus_ids",
        "inchikey": "equivalent_inchikeys",
        "name": "equivalent_names",
    }.get(column)

    for pos, row in db.reset_index(drop=True).iterrows():
        raw_values = [row.get(column, "")]
        if alias_column and alias_column in db.columns:
            raw_values.extend(split_alias_identifiers(row.get(alias_column, "")))

        seen_row = set()
        for raw in raw_values:
            value = str(raw or "").strip()
            if not value:
                continue
            key = (
                value.casefold()
                if column == "name"
                else value.upper()
                if column in {"inchikey", "lotus_id", "chemical_identity_key"}
                else value
            )
            if key in seen_row:
                continue
            seen_row.add(key)
            hits[key].append(pos)

    return {
        key: positions[0]
        for key, positions in hits.items()
        if len(set(positions)) == 1
    }

def build_lookup(db: pd.DataFrame, column: str) -> dict[str, int]:
    if column == "chemical_identity_key":
        return build_unique_lookup(db, column)

    lookup: dict[str, int] = {}
    alias_column = {
        "lotus_id": "equivalent_lotus_ids",
        "inchikey": "equivalent_inchikeys",
        "name": "equivalent_names",
    }.get(column)

    for pos, row in db.reset_index(drop=True).iterrows():
        raw_values = [row.get(column, "")]
        if alias_column and alias_column in db.columns:
            raw_values.extend(split_alias_identifiers(row.get(alias_column, "")))

        for raw in raw_values:
            value = str(raw or "").strip()
            if not value:
                continue
            key = (
                value.casefold()
                if column == "name"
                else value.upper()
                if column in {"inchikey", "lotus_id", "chemical_identity_key"}
                else value
            )
            lookup.setdefault(key, pos)
    return lookup


def match_annotations(
    annotations: pd.DataFrame,
    chemistry: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Match Study Annotations to the Atlas.

    Priority:
      1. SMILES-derived canonical BPM chemical identity
      2. exact InChIKey
      3. exact LOTUS ID, including reconciled LOTUS aliases
      4. exact/canonical SMILES
      5. exact name
      6. unique normalized chemical name
      7. unique database synonym/alias, when available

    Steps 5-6 are experimental-ingestion fallbacks only. Benchmark matching is
    unchanged because benchmark trials are built directly from resolved Atlas IDs.
    """
    match_order = ["chemical_identity_key", "inchikey", "lotus_id", "smiles", "name"]
    lookups = {
        column: build_lookup(chemistry, column)
        for column in match_order
    }
    normalized_names, alias_names = build_experimental_name_lookup(
        chemistry
    )

    matched: list[dict[str, Any]] = []
    unmatched: list[dict[str, Any]] = []

    for annotation_index, row in annotations.iterrows():
        found_pos: int | None = None
        method = ""

        # Exact matching first.
        for column in match_order:
            value = str(row.get(column, "")).strip()
            if not value:
                continue

            key = (
                value.casefold()
                if column == "name"
                else value.upper()
                if column in {"inchikey", "lotus_id", "chemical_identity_key"}
                else value
            )
            if key in lookups[column]:
                found_pos = lookups[column][key]
                method = column
                break

        # Conservative normalized-name fallback.
        if found_pos is None:
            raw_name = str(row.get("name", "")).strip()
            normalized = normalize_chemical_name_for_matching(
                raw_name
            )
            if normalized:
                if normalized in normalized_names:
                    found_pos = normalized_names[normalized]
                    method = "normalized_name"
                elif normalized in alias_names:
                    found_pos = alias_names[normalized]
                    method = "database_alias"

        if found_pos is None:
            item = row.to_dict()
            item["annotation_row"] = int(annotation_index) + 1
            item["matching_status"] = "unmatched"
            item["normalized_name_attempt"] = (
                normalize_chemical_name_for_matching(
                    row.get("name", "")
                )
            )
            unmatched.append(item)
            continue

        compound = chemistry.iloc[found_pos].to_dict()
        compound["chem_position"] = int(found_pos)
        compound["match_method"] = method
        compound["annotation_row"] = int(annotation_index) + 1
        compound["detected"] = True

        for column, value in row.items():
            if column in MATCH_COLUMNS or pd.isna(value):
                continue
            # Standardized experimental fields already carry the `study_`
            # namespace and must not become study_study_* after matching.
            if str(column).startswith("study_") or column in {
                "derived_inchikey", "normalized_smiles", "identity_match_basis"
            }:
                compound[str(column)] = value
            else:
                compound[f"study_{column}"] = value

        matched.append(compound)

    # One input row = one experimental feature. Multiple features are allowed
    # to resolve to the same chemical record_id and must never be collapsed here.
    matched_df = pd.DataFrame(matched).reset_index(drop=True)
    return matched_df, pd.DataFrame(unmatched)


def expand_detected_features_in_graph(
    graph: nx.DiGraph,
    matched: pd.DataFrame,
) -> tuple[nx.DiGraph, pd.DataFrame, pd.DataFrame]:
    """
    Replace each chemical-level detected anchor in the presentation graph with
    one node per experimental feature, while retaining the resolved chemical ID
    as `chemical_record_id`.

    This is intentionally a presentation/export expansion. Biosynthetic scoring
    continues to operate on chemical identities so repeated GNPS/MZmine features
    do not artificially multiply biological evidence.
    """
    if matched is None or matched.empty or "study_feature_node_id" not in matched.columns:
        node_df = pd.DataFrame([{"record_id": nid, **attrs} for nid, attrs in graph.nodes(data=True)])
        edge_df = pd.DataFrame([{"source": u, "target": v, **attrs} for u, v, attrs in graph.edges(data=True)])
        return graph, node_df, edge_df

    out = graph.copy()
    for chemical_id, group in matched.groupby("record_id", sort=False):
        chemical_id = str(chemical_id)
        if chemical_id not in out:
            continue

        base_attrs = dict(out.nodes[chemical_id])
        in_edges = [(u, chemical_id, dict(data)) for u, _, data in out.in_edges(chemical_id, data=True)]
        out_edges = [(chemical_id, v, dict(data)) for _, v, data in out.out_edges(chemical_id, data=True)]

        feature_nodes: list[str] = []
        for _, feature in group.iterrows():
            feature_node_id = str(feature.get("study_feature_node_id", "")).strip()
            if not feature_node_id:
                continue
            attrs = dict(base_attrs)
            attrs["record_id"] = feature_node_id
            attrs["chemical_record_id"] = chemical_id
            attrs["study_feature_id"] = str(feature.get("study_feature_id", ""))
            attrs["study_feature_id_source"] = str(feature.get("study_feature_id_source", ""))
            attrs["study_annotation_row"] = str(feature.get("study_annotation_row", feature.get("annotation_row", "")))
            attrs["feature_level_detected"] = True
            attrs["detected"] = True
            attrs["role"] = "detected"

            for col, value in feature.items():
                if str(col).startswith("study_") or col in {
                    "derived_inchikey", "normalized_smiles", "match_method", "annotation_row"
                }:
                    if pd.notna(value):
                        attrs[str(col)] = value.item() if isinstance(value, np.generic) else value

            compound_label = str(base_attrs.get("label", chemical_id)).strip() or chemical_id
            fid = attrs["study_feature_id"]
            attrs["label"] = f"{compound_label} [{fid}]" if fid else compound_label
            out.add_node(feature_node_id, **attrs)
            feature_nodes.append(feature_node_id)

        if not feature_nodes:
            continue

        for feature_node_id in feature_nodes:
            for u, _, data in in_edges:
                source = feature_node_id if u == chemical_id else u
                if source != feature_node_id:
                    out.add_edge(source, feature_node_id, **data)
            for _, v, data in out_edges:
                target = feature_node_id if v == chemical_id else v
                if target != feature_node_id:
                    out.add_edge(feature_node_id, target, **data)

        out.remove_node(chemical_id)

    node_df = pd.DataFrame(
        [{"record_id": node_id, **attrs} for node_id, attrs in out.nodes(data=True)]
    )
    edge_df = pd.DataFrame(
        [{"source": u, "target": v, **attrs} for u, v, attrs in out.edges(data=True)]
    )
    return out, node_df, edge_df


def infer_transformation(mass_a: float, mass_b: float, tolerance: float) -> tuple[str, float]:
    delta = abs(mass_b - mass_a)
    best_mass, best_name = min(TRANSFORMATIONS, key=lambda item: abs(delta - item[0]))
    error = abs(delta - best_mass)
    if error <= tolerance:
        return best_name, delta
    return "structural similarity", delta


def nearest_hit_selection(
    chemistry: pd.DataFrame,
    fingerprints: list[Any],
    matched: pd.DataFrame,
    neighbors_per_hit: int,
    min_similarity: float,
) -> dict[int, dict[str, Any]]:
    """
    Structural candidate portal: detected -> Morgan similarity -> Top-N.

    Uses partial selection rather than sorting the complete chemical space for
    every detected compound. This preserves the Top-N result while avoiding an
    O(N log N) full sort per seed.
    """
    selected: dict[int, dict[str, Any]] = {}
    n_total = len(fingerprints)
    if n_total == 0:
        return selected

    top_n = max(int(neighbors_per_hit), 1)

    for _, hit in matched.iterrows():
        hit_pos = int(hit["chem_position"])
        hit_id = str(hit["record_id"])
        selected[hit_pos] = {
            "detected": True,
            "similarity_to_hit": 1.0,
            "nearest_hit": hit_id,
            "structural_candidate": False,
            "biosynthetic_candidate": False,
            "candidate_origin": "detected",
            "biosynthetic_depth": 0,
            "biosynthetic_seed_ids": "",
        }

        similarities = np.asarray(
            DataStructs.BulkTanimotoSimilarity(
                fingerprints[hit_pos], fingerprints
            ),
            dtype=float,
        )

        # Pull only a small candidate pool around the requested Top-N.
        # Extra slots allow the seed itself and below-threshold entries to be skipped.
        pool_size = min(n_total, max(top_n * 4 + 8, top_n + 1))
        if pool_size < n_total:
            candidate_pool = np.argpartition(
                similarities, -pool_size
            )[-pool_size:]
            ordered = candidate_pool[
                np.argsort(similarities[candidate_pool])[::-1]
            ]
        else:
            ordered = np.argsort(similarities)[::-1]

        count = 0
        for candidate_pos in ordered:
            candidate_pos = int(candidate_pos)
            similarity = float(similarities[candidate_pos])

            if candidate_pos == hit_pos:
                continue
            if similarity < min_similarity:
                # The pool is sorted descending, so the rest will also fail.
                break

            previous = selected.get(candidate_pos)
            if previous is None or similarity > float(
                previous.get("similarity_to_hit", 0.0)
            ):
                selected[candidate_pos] = {
                    "detected": False,
                    "similarity_to_hit": similarity,
                    "nearest_hit": hit_id,
                    "structural_candidate": True,
                    "biosynthetic_candidate": bool(
                        previous.get("biosynthetic_candidate", False)
                    ) if previous else False,
                    "candidate_origin": (
                        "structural + biosynthetic"
                        if previous and previous.get("biosynthetic_candidate", False)
                        else "structural"
                    ),
                    "biosynthetic_depth": int(
                        previous.get("biosynthetic_depth", 0)
                    ) if previous else 0,
                    "biosynthetic_seed_ids": str(
                        previous.get("biosynthetic_seed_ids", "")
                    ) if previous else "",
                    "curated_context": bool(
                        previous.get("curated_context", False)
                    ) if previous else False,
                }

            count += 1
            if count >= top_n:
                break

    return selected


def add_biosynthetic_candidates(
    selected: dict[int, dict[str, Any]],
    chemistry: pd.DataFrame,
    matched: pd.DataFrame,
    resolved_df: pd.DataFrame,
    depth: int,
) -> dict[int, dict[str, Any]]:
    """
    Biosynthetic candidate portal: detected -> curated PlantCyc network -> candidate.

    This traversal starts ONLY from experimentally detected compounds. It is
    independent of Morgan similarity and therefore can recover curated
    precursor/product hypotheses that are structurally distant from the seed.
    """
    if resolved_df is None or resolved_df.empty or depth < 1:
        return selected

    record_to_pos = {
        str(record_id): int(pos)
        for pos, record_id in enumerate(chemistry["record_id"].astype(str))
    }
    detected_ids = set(matched["record_id"].astype(str))

    adjacency: dict[str, set[str]] = defaultdict(set)
    for _, edge in resolved_df.iterrows():
        source_id = str(edge.get("atlas_source_id", ""))
        target_id = str(edge.get("atlas_target_id", ""))
        if not source_id or not target_id:
            continue
        adjacency[source_id].add(target_id)
        adjacency[target_id].add(source_id)

    # Track the shortest curated distance and all detected seeds reaching it.
    best_depth: dict[str, int] = {}
    seed_support: dict[str, set[str]] = defaultdict(set)

    for seed_id in sorted(detected_ids):
        frontier = {seed_id}
        visited = {seed_id}
        for step in range(1, int(depth) + 1):
            next_frontier: set[str] = set()
            for node_id in frontier:
                next_frontier.update(adjacency.get(node_id, set()))
            next_frontier -= visited
            if not next_frontier:
                break
            for node_id in next_frontier:
                if node_id in detected_ids:
                    continue
                current = best_depth.get(node_id)
                if current is None or step < current:
                    best_depth[node_id] = step
                    seed_support[node_id] = {seed_id}
                elif step == current:
                    seed_support[node_id].add(seed_id)
            visited.update(next_frontier)
            frontier = next_frontier

    for node_id, step in best_depth.items():
        pos = record_to_pos.get(node_id)
        if pos is None:
            continue
        previous = selected.get(pos)
        seeds = "|".join(sorted(seed_support.get(node_id, set())))
        if previous is None:
            selected[pos] = {
                "detected": False,
                "similarity_to_hit": 0.0,
                "nearest_hit": "",
                "structural_candidate": False,
                "biosynthetic_candidate": True,
                "candidate_origin": "biosynthetic",
                "biosynthetic_depth": int(step),
                "biosynthetic_seed_ids": seeds,
                "curated_context": True,
            }
        elif not previous.get("detected", False):
            previous["biosynthetic_candidate"] = True
            previous["candidate_origin"] = (
                "structural + biosynthetic"
                if previous.get("structural_candidate", False)
                else "biosynthetic"
            )
            old_depth = int(previous.get("biosynthetic_depth", 0) or 0)
            previous["biosynthetic_depth"] = (
                int(step) if old_depth == 0 else min(old_depth, int(step))
            )
            old_seeds = {
                token for token in str(previous.get("biosynthetic_seed_ids", "")).split("|")
                if token
            }
            old_seeds.update(seed_support.get(node_id, set()))
            previous["biosynthetic_seed_ids"] = "|".join(sorted(old_seeds))
            previous["curated_context"] = True

    return selected


def edge_endpoint_to_id(value: str, db: pd.DataFrame) -> str | None:
    """Legacy generic resolver retained for backward compatibility."""
    raw = str(value).strip()
    if not raw:
        return None
    for column in ["record_id", "lotus_id", "inchikey", "name"]:
        values = db[column].fillna("").astype(str)
        if column == "name":
            matches = values.str.casefold().eq(raw.casefold())
        elif column in {"inchikey", "lotus_id"}:
            matches = values.str.upper().eq(raw.upper())
        else:
            matches = values.eq(raw)
        if matches.any():
            return str(db.loc[matches.idxmax(), "record_id"])
    return None


def is_generic_or_unsupported_smiles(value: Any) -> bool:
    """Fast filter for generic/abbreviated PlantCyc structures."""
    raw = str(value or "").strip()
    if not raw or raw.lower() == "nan":
        return True
    generic_tokens = ("[R]", "[R1]", "[R2]", "[R3]", "[R4]", "[a", "[A")
    if any(token in raw for token in generic_tokens):
        return True
    if raw.count("[") != raw.count("]"):
        return True
    if raw.count("(") != raw.count(")"):
        return True
    return False


def canonicalize_smiles_value(value: Any) -> str:
    """Return canonical RDKit SMILES when possible."""
    raw = str(value or "").strip()
    if is_generic_or_unsupported_smiles(raw):
        return ""
    try:
        mol = Chem.MolFromSmiles(raw)
        if mol is None:
            return ""
        return Chem.MolToSmiles(mol, canonical=True)
    except Exception:
        return ""


def split_endpoint_candidates(value: Any) -> list[str]:
    """
    Split multi-valued identifier fields conservatively.

    PlantCyc builder fields may occasionally contain pipe-separated identifiers.
    SMILES should normally be singular, but this helper is used only for
    identifiers/names unless explicitly called otherwise.
    """
    raw = str(value or "").strip()
    if not raw or raw.lower() == "nan":
        return []
    return [part.strip() for part in raw.split("|") if part.strip()]


@st.cache_resource(show_spinner=False)
def build_curated_endpoint_lookups(db_json: str) -> dict[str, dict[str, str]]:
    """
    Build endpoint lookup dictionaries.

    chemical_identity_key is deliberately UNIQUE-ONLY so multiple PlantCyc
    records sharing one normalized parent cannot be silently collapsed.
    """
    db = pd.read_json(io.StringIO(db_json), orient="split")

    raw_hits: dict[str, dict[str, list[str]]] = {
        "chemical_identity_key": defaultdict(list),
        "inchikey": defaultdict(list),
        "canonical_smiles": defaultdict(list),
        "record_id": defaultdict(list),
        "lotus_id": defaultdict(list),
        "name": defaultdict(list),
    }

    for _, row in db.iterrows():
        record_id = str(row.get("record_id", "")).strip()
        if not record_id:
            continue

        identity = str(row.get("chemical_identity_key", "") or "").strip().upper()
        if identity:
            raw_hits["chemical_identity_key"][identity].append(record_id)

        ikey = str(row.get("inchikey", "")).strip().upper()
        if ikey:
            raw_hits["inchikey"][ikey].append(record_id)
        for alias in split_alias_identifiers(row.get("equivalent_inchikeys", "")):
            raw_hits["inchikey"][alias.upper()].append(record_id)

        smi = str(row.get("smiles", "")).strip()
        if smi and not is_generic_or_unsupported_smiles(smi):
            canonical = canonicalize_smiles_value(smi)
            if canonical:
                raw_hits["canonical_smiles"][canonical].append(record_id)

        raw_hits["record_id"][record_id].append(record_id)

        lotus = str(row.get("lotus_id", "")).strip().upper()
        if lotus:
            raw_hits["lotus_id"][lotus].append(record_id)
        for alias in split_alias_identifiers(row.get("equivalent_lotus_ids", "")):
            raw_hits["lotus_id"][alias.upper()].append(record_id)

        name = str(row.get("name", "")).strip().casefold()
        if name:
            raw_hits["name"][name].append(record_id)
        for alias in split_alias_identifiers(row.get("equivalent_names", "")):
            raw_hits["name"][alias.casefold()].append(record_id)

    lookups: dict[str, dict[str, str]] = {}
    for kind, hits in raw_hits.items():
        if kind == "record_id":
            lookups[kind] = {key: vals[0] for key, vals in hits.items()}
        else:
            lookups[kind] = {
                key: vals[0]
                for key, vals in hits.items()
                if len(set(vals)) == 1
            }
    return lookups


def resolve_curated_endpoint(
    edge: pd.Series | dict[str, Any],
    prefix: str,
    db: pd.DataFrame,
    lookups: dict[str, dict[str, str]] | None = None,
) -> tuple[str | None, str, str]:
    """
    Resolve curated endpoints conservatively.

    Strongest evidence is exact source InChIKey, followed by unique canonical
    identity, canonical SMILES, explicit source ID, and finally name/generic ID.
    """
    if lookups is None:
        lookups = build_curated_endpoint_lookups(db.to_json(orient="split"))

    field = f"{prefix}_inchikey"
    if field in edge:
        for candidate in split_endpoint_candidates(edge.get(field, "")):
            hit = lookups["inchikey"].get(candidate.upper())
            if hit:
                return hit, "inchikey", candidate

    field = f"{prefix}_chemical_identity_key"
    if field in edge:
        for candidate in split_endpoint_candidates(edge.get(field, "")):
            key = inchikey_without_protonation(candidate) or candidate.upper()
            hit = lookups["chemical_identity_key"].get(key)
            if hit:
                return hit, "unique_chemical_identity_key", candidate

    field = f"{prefix}_smiles"
    if field in edge:
        canonical = canonicalize_smiles_value(edge.get(field, ""))
        if canonical:
            hit = lookups["canonical_smiles"].get(canonical)
            if hit:
                return hit, "canonical_smiles", canonical

    field = f"{prefix}_id"
    if field in edge:
        for candidate in split_endpoint_candidates(edge.get(field, "")):
            hit = (
                lookups["record_id"].get(candidate)
                or lookups["lotus_id"].get(candidate.upper())
                or lookups["inchikey"].get(candidate.upper())
                or lookups["name"].get(candidate.casefold())
            )
            if hit:
                return hit, "endpoint_id", candidate

    raw = str(edge.get(prefix, "") or "").strip()
    if raw:
        hit = (
            lookups["record_id"].get(raw)
            or lookups["lotus_id"].get(raw.upper())
            or lookups["inchikey"].get(raw.upper())
            or lookups["name"].get(raw.casefold())
        )
        if hit:
            return hit, "name_or_generic_id", raw

    return None, "unresolved", ""


def build_atlas_network(
    chemistry: pd.DataFrame,
    fingerprints: list[Any],
    matched: pd.DataFrame,
    curated_edges: pd.DataFrame | None,
    neighbors_per_hit: int,
    min_similarity: float,
    transformation_tolerance: float,
    connect_neighbors: bool,
    max_neighbor_edges: int,
    include_curated_context: bool,
    curated_depth: int,
    enable_structural_candidates: bool = True,
    enable_biosynthetic_candidates: bool = True,
    biosynthetic_candidate_depth: int = 1,
) -> tuple[nx.DiGraph, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    # Resolve PlantCyc edges once, then build the two candidate portals
    # independently before taking their union.
    curated_resolved: list[dict[str, Any]] = []
    if curated_edges is not None and not curated_edges.empty:
        curated_lookups = build_curated_endpoint_lookups(chemistry.to_json(orient="split"))
        for _, edge in curated_edges.iterrows():
            source_id, source_method, source_value = resolve_curated_endpoint(edge, "source", chemistry, curated_lookups)
            target_id, target_method, target_value = resolve_curated_endpoint(edge, "target", chemistry, curated_lookups)
            if source_id and target_id:
                item = edge.to_dict()
                # These IDs are Atlas/LOTUS record IDs, not PlantCyc source_id/target_id.
                item["atlas_source_id"] = source_id
                item["atlas_target_id"] = target_id
                item["source_match_method"] = source_method
                item["target_match_method"] = target_method
                item["source_match_value"] = source_value
                item["target_match_value"] = target_value
                curated_resolved.append(item)

    resolved_df = pd.DataFrame(curated_resolved)

    # -------------------------------------------------------------
    # Dual candidate generation
    # -------------------------------------------------------------
    # Portal 1: structural similarity. Portal 2: curated biosynthetic
    # neighborhood. Their union is created BEFORE ranking/visualization.
    if enable_structural_candidates:
        selected = nearest_hit_selection(
            chemistry,
            fingerprints,
            matched,
            neighbors_per_hit,
            min_similarity,
        )
    else:
        selected = {}
        for _, hit in matched.iterrows():
            hit_pos = int(hit["chem_position"])
            hit_id = str(hit["record_id"])
            selected[hit_pos] = {
                "detected": True,
                "similarity_to_hit": 1.0,
                "nearest_hit": hit_id,
                "structural_candidate": False,
                "biosynthetic_candidate": False,
                "candidate_origin": "detected",
                "biosynthetic_depth": 0,
                "biosynthetic_seed_ids": "",
            }

    if enable_biosynthetic_candidates:
        selected = add_biosynthetic_candidates(
            selected,
            chemistry,
            matched,
            resolved_df,
            biosynthetic_candidate_depth,
        )

    if include_curated_context and not resolved_df.empty:
        record_to_pos = {str(v): i for i, v in enumerate(chemistry["record_id"])}
        current_ids = {str(chemistry.iloc[pos]["record_id"]) for pos in selected}
        frontier = set(current_ids)
        for _ in range(curated_depth):
            next_frontier: set[str] = set()
            for _, edge in resolved_df.iterrows():
                source_id, target_id = str(edge["atlas_source_id"]), str(edge["atlas_target_id"])
                if source_id in frontier or target_id in frontier:
                    next_frontier.update([source_id, target_id])
            for node_id in next_frontier:
                pos = record_to_pos.get(node_id)
                if pos is not None and pos not in selected:
                    selected[pos] = {
                        "detected": False,
                        "similarity_to_hit": 0.0,
                        "nearest_hit": "",
                        "structural_candidate": False,
                        "biosynthetic_candidate": False,
                        "candidate_origin": "curated_context",
                        "biosynthetic_depth": 0,
                        "biosynthetic_seed_ids": "",
                        "curated_context": True,
                    }
            frontier = next_frontier - current_ids
            current_ids.update(next_frontier)

    graph = nx.DiGraph()
    node_rows: list[dict[str, Any]] = []
    selected_ids: set[str] = set()

    for pos, meta in selected.items():
        row = chemistry.iloc[pos]
        node_id = str(row["record_id"])
        selected_ids.add(node_id)
        is_detected = bool(meta.get("detected", False))
        has_classification = any(str(row.get(c, "")).strip() for c in ["class", "superclass", "pathway"])
        is_candidate = bool(
            meta.get("structural_candidate", False)
            or meta.get("biosynthetic_candidate", False)
        )
        role = (
            "detected"
            if is_detected
            else "candidate"
            if is_candidate
            else "curated"
            if meta.get("curated_context")
            else "orphan"
        )
        attributes = {
            "label": str(row.get("name", "")).strip() or node_id,
            "record_id": node_id,
            "lotus_id": str(row.get("lotus_id", "")),
            "inchikey": str(row.get("inchikey", "")),
            "chemical_identity_key": str(row.get("chemical_identity_key", "")),
            "chemical_identity_key_broad": str(row.get("chemical_identity_key_broad", "")),
            "equivalent_lotus_ids": str(row.get("equivalent_lotus_ids", "")),
            "equivalent_expansion_record_ids": str(row.get("equivalent_expansion_record_ids", "")),
            "equivalent_names": str(row.get("equivalent_names", "")),
            "equivalent_inchikeys": str(row.get("equivalent_inchikeys", "")),
            "identity_sources": str(row.get("identity_sources", "")),
            "identity_reconciliation_basis": str(row.get("identity_reconciliation_basis", "")),
            "smiles": str(row.get("smiles", "")),
            "formula": str(row.get("formula", "")),
            "exact_mass": safe_float(row.get("exact_mass", 0.0)),
            "class": str(row.get("class", "")),
            "superclass": str(row.get("superclass", "")),
            "pathway": str(row.get("pathway", "")),
            "organism": str(row.get("organism", "")),
            "taxonomy": str(row.get("taxonomy", "")),
            "plantcyc_types": str(row.get("types", "")),
            "classification_source": str(row.get("classification_source", "")),
            "database_origin": str(row.get("database_origin", row.get("source_database", ""))),
            "source_database": str(row.get("source_database", row.get("database_origin", ""))),
            "plantcyc_id": (
                node_id
                if str(row.get("database_origin", row.get("source_database", ""))).casefold() == "plantcyc"
                else ""
            ),
            "detected": is_detected,
            "role": role,
            "similarity_to_hit": safe_float(meta.get("similarity_to_hit", 0.0)),
            "nearest_hit": str(meta.get("nearest_hit", "")),
            "candidate_origin": str(meta.get("candidate_origin", "")),
            "structural_candidate": bool(meta.get("structural_candidate", False)),
            "biosynthetic_candidate": bool(meta.get("biosynthetic_candidate", False)),
            "biosynthetic_depth": int(meta.get("biosynthetic_depth", 0) or 0),
            "biosynthetic_seed_ids": str(meta.get("biosynthetic_seed_ids", "")),
            "curated_context": bool(meta.get("curated_context", False)),
            "classified": has_classification,
            "pathway_names": "",
            "pathway_ids": "",
            "pathway_count": 0,
        }
        graph.add_node(node_id, **attributes)
        node_rows.append(attributes)

    edge_rows: list[dict[str, Any]] = []

    # Curated, directional biosynthetic edges
    if not resolved_df.empty:
        for _, edge in resolved_df.iterrows():
            source_id, target_id = str(edge["atlas_source_id"]), str(edge["atlas_target_id"])
            if source_id not in selected_ids or target_id not in selected_ids:
                continue
            attributes = {
                "relationship": str(edge.get("reaction", "biosynthetic reaction")) or "biosynthetic reaction",
                "reaction": str(edge.get("reaction", "biosynthetic reaction")) or "biosynthetic reaction",
                "reaction_id": str(edge.get("reaction_id", "")),
                "enzyme": str(edge.get("enzyme", "")),
                "ec_numbers": str(edge.get("ec_numbers", edge.get("ec_number", ""))),
                "pathway": str(edge.get("pathway", "")),
                "pathway_id": str(edge.get("pathway_id", "")),
                "evidence": str(edge.get("evidence", "curated")),
                "source_database": str(edge.get("source_database", "PlantCyc")) or "PlantCyc",
                "edge_basis": str(edge.get("edge_basis", "")),
                "citations": str(edge.get("citations", "")),
                "confidence": safe_float(edge.get("confidence", 1.0), 1.0),
                "similarity": np.nan,
                "mass_delta": abs(graph.nodes[target_id]["exact_mass"] - graph.nodes[source_id]["exact_mass"]),
                "edge_type": "curated",
                "directed": bool(edge.get("directed", True)),
            }
            graph.add_edge(source_id, target_id, **attributes)
            edge_rows.append({"source": source_id, "target": target_id, **attributes})

    # Inferred links from every candidate to its closest detected compound
    for pos, meta in selected.items():
        if bool(meta.get("detected", False)) or not meta.get("nearest_hit"):
            continue
        source_id = str(meta["nearest_hit"])
        target_id = str(chemistry.iloc[pos]["record_id"])
        if source_id not in graph or target_id not in graph or graph.has_edge(source_id, target_id):
            continue
        relationship, delta = infer_transformation(
            graph.nodes[source_id]["exact_mass"],
            graph.nodes[target_id]["exact_mass"],
            transformation_tolerance,
        )
        attributes = {
            "relationship": relationship,
            "reaction": relationship,
            "reaction_id": "",
            "enzyme": "",
            "ec_numbers": "",
            "pathway": "",
            "pathway_id": "",
            "evidence": "mass difference + structural similarity",
            "source_database": "Biosynthetic Engine",
            "edge_basis": "structural similarity + mass difference",
            "citations": "",
            "confidence": safe_float(meta.get("similarity_to_hit", 0.0)),
            "similarity": safe_float(meta.get("similarity_to_hit", 0.0)),
            "mass_delta": delta,
            "edge_type": "inferred",
            "directed": False,
        }
        graph.add_edge(source_id, target_id, **attributes)
        edge_rows.append({"source": source_id, "target": target_id, **attributes})

    # Optional dense neighborhood links
    if connect_neighbors:
        selected_positions = list(selected.keys())
        pairs: list[tuple[float, int, int]] = []
        local_threshold = max(min_similarity, 0.75)
        for offset, pos_a in enumerate(selected_positions[:-1]):
            remaining = selected_positions[offset + 1 :]
            similarities = DataStructs.BulkTanimotoSimilarity(
                fingerprints[pos_a], [fingerprints[pos_b] for pos_b in remaining]
            )
            for rel_index, similarity in enumerate(similarities):
                if similarity >= local_threshold:
                    pairs.append((float(similarity), pos_a, remaining[rel_index]))

        for similarity, pos_a, pos_b in sorted(pairs, reverse=True)[:max_neighbor_edges]:
            source_id = str(chemistry.iloc[pos_a]["record_id"])
            target_id = str(chemistry.iloc[pos_b]["record_id"])
            if graph.has_edge(source_id, target_id) or graph.has_edge(target_id, source_id):
                continue
            relationship, delta = infer_transformation(
                graph.nodes[source_id]["exact_mass"],
                graph.nodes[target_id]["exact_mass"],
                transformation_tolerance,
            )
            attributes = {
                "relationship": relationship,
                "reaction": relationship,
                "reaction_id": "",
                "enzyme": "",
                "ec_numbers": "",
                "pathway": "",
                "pathway_id": "",
                "evidence": "local structural neighborhood",
                "source_database": "Biosynthetic Engine",
                "edge_basis": "candidate neighborhood",
                "citations": "",
                "confidence": similarity,
                "similarity": similarity,
                "mass_delta": delta,
                "edge_type": "neighborhood",
                "directed": False,
            }
            graph.add_edge(source_id, target_id, **attributes)
            edge_rows.append({"source": source_id, "target": target_id, **attributes})

    # Derive pathway memberships from curated edges touching each node.
    node_pathways: dict[str, set[str]] = defaultdict(set)
    node_pathway_ids: dict[str, set[str]] = defaultdict(set)

    for source_id, target_id, edge_data in graph.edges(data=True):
        if str(edge_data.get("edge_type", "")) != "curated":
            continue
        pathway_name = str(edge_data.get("pathway", "")).strip()
        pathway_id = str(edge_data.get("pathway_id", "")).strip()
        if pathway_name:
            node_pathways[source_id].add(pathway_name)
            node_pathways[target_id].add(pathway_name)
        if pathway_id:
            node_pathway_ids[source_id].add(pathway_id)
            node_pathway_ids[target_id].add(pathway_id)

    for node_id in graph.nodes:
        names = sorted(node_pathways.get(node_id, set()))
        ids = sorted(node_pathway_ids.get(node_id, set()))
        graph.nodes[node_id]["pathway_names"] = "|".join(names)
        graph.nodes[node_id]["pathway_ids"] = "|".join(ids)
        graph.nodes[node_id]["pathway_count"] = len(names)

    node_df = pd.DataFrame(
        [{"record_id": node_id, **attrs} for node_id, attrs in graph.nodes(data=True)]
    )
    edge_df = pd.DataFrame(edge_rows)
    return graph, node_df, edge_df, resolved_df



# =========================================================
# BENCHMARK MODE
# =========================================================
@st.cache_data(show_spinner=False)
def resolve_curated_edges_for_benchmark(
    curated_edges: pd.DataFrame,
    chemistry: pd.DataFrame,
) -> pd.DataFrame:
    """Resolve user-supplied pathway endpoints to atlas record IDs."""
    if curated_edges is None or curated_edges.empty:
        return pd.DataFrame()

    resolved: list[dict[str, Any]] = []
    curated_lookups = build_curated_endpoint_lookups(chemistry.to_json(orient="split"))
    for _, edge in curated_edges.iterrows():
        source_id, source_method, source_value = resolve_curated_endpoint(edge, "source", chemistry, curated_lookups)
        target_id, target_method, target_value = resolve_curated_endpoint(edge, "target", chemistry, curated_lookups)
        if not source_id or not target_id:
            continue

        item = edge.to_dict()
        item["atlas_source_id"] = source_id
        item["atlas_target_id"] = target_id
        item["source_match_method"] = source_method
        item["target_match_method"] = target_method
        item["source_match_value"] = source_value
        item["target_match_value"] = target_value
        resolved.append(item)

    return pd.DataFrame(resolved)


def benchmark_pathway_nodes(
    resolved_edges: pd.DataFrame,
    pathway_name: str,
) -> list[str]:
    """Return unique Atlas compound IDs participating in one curated pathway."""
    if resolved_edges.empty:
        return []

    working = resolved_edges.copy()
    if pathway_name != "All curated pathways":
        pathway_values = working["pathway"].fillna("").astype(str)
        working = working.loc[pathway_values.eq(pathway_name)]

    node_ids = set(working["atlas_source_id"].astype(str))
    node_ids.update(working["atlas_target_id"].astype(str))
    return sorted(node_ids)


def plantcyc_metadata_for_atlas_node(
    atlas_id: str,
    pathway_edges: pd.DataFrame,
    plantcyc_reference: pd.DataFrame | None,
) -> tuple[str, dict[str, Any]]:
    """
    Recover PlantCyc metadata directly from the original PlantCyc compound table.

    Curated edges retain both:
      - atlas_source_id / atlas_target_id: resolved node in the combined search space
      - source_id / target_id: original PlantCyc compound frame ID

    Therefore a PlantCyc compound can still be recovered even when the Atlas
    node itself corresponds to a LOTUS record matched by InChIKey/SMILES/name.
    """
    if plantcyc_reference is None or plantcyc_reference.empty:
        return "", {}

    ref = plantcyc_reference.copy()
    ref_ids = ref["record_id"].fillna("").astype(str)
    ref_lookup = {
        str(record_id): pos
        for pos, record_id in enumerate(ref_ids)
        if str(record_id).strip()
    }

    candidates: list[str] = []

    source_matches = pathway_edges.loc[
        pathway_edges["atlas_source_id"].astype(str).eq(str(atlas_id))
    ]
    if "source_id" in source_matches.columns:
        candidates.extend(
            str(value).strip()
            for value in source_matches["source_id"].fillna("")
            if str(value).strip()
        )

    target_matches = pathway_edges.loc[
        pathway_edges["atlas_target_id"].astype(str).eq(str(atlas_id))
    ]
    if "target_id" in target_matches.columns:
        candidates.extend(
            str(value).strip()
            for value in target_matches["target_id"].fillna("")
            if str(value).strip()
        )

    # Preserve order but remove duplicates.
    candidates = list(dict.fromkeys(candidates))

    for plantcyc_id in candidates:
        pos = ref_lookup.get(plantcyc_id)
        if pos is not None:
            return plantcyc_id, ref.iloc[pos].to_dict()

    # Fallback: Atlas node itself may already be the PlantCyc frame ID.
    pos = ref_lookup.get(str(atlas_id))
    if pos is not None:
        return str(atlas_id), ref.iloc[pos].to_dict()

    return "", {}


def choose_metadata_value(
    primary: dict[str, Any],
    fallback: pd.Series | dict[str, Any],
    field: str,
) -> str:
    """Prefer direct PlantCyc metadata; fall back to the chemistry row."""
    value = str(primary.get(field, "") if primary else "").strip()
    if value and value.lower() != "nan":
        return value
    fallback_value = str(fallback.get(field, "")).strip()
    return "" if fallback_value.lower() == "nan" else fallback_value


def build_benchmark_trials(
    resolved_edges: pd.DataFrame,
    chemistry: pd.DataFrame,
    pathway_name: str,
    plantcyc_reference: pd.DataFrame | None = None,
) -> list[dict[str, Any]]:
    """
    Build pathway-specific masked-metabolite trials.

    Important:
    - "All curated pathways" means sample trials FROM all eligible pathways.
    - It does NOT merge all pathways into a single giant pathway context.
    - The same metabolite may legitimately appear in more than one trial when
      it belongs to more than one curated pathway.
    """
    if resolved_edges.empty:
        return []

    id_to_pos = {
        str(record_id): pos
        for pos, record_id in enumerate(chemistry["record_id"].astype(str))
    }

    working = resolved_edges.copy()
    working["pathway"] = working["pathway"].fillna("").astype(str).str.strip()
    if "pathway_id" not in working.columns:
        working["pathway_id"] = ""
    working["pathway_id"] = working["pathway_id"].fillna("").astype(str).str.strip()

    if pathway_name != "All curated pathways":
        working = working.loc[working["pathway"].eq(pathway_name)]

    trials: list[dict[str, Any]] = []

    # Treat pathway name + pathway_id as the gold-standard context.
    grouped = working.groupby(["pathway", "pathway_id"], dropna=False, sort=True)

    for (true_pathway, true_pathway_id), pathway_edges in grouped:
        true_pathway = str(true_pathway).strip()
        true_pathway_id = str(true_pathway_id).strip()

        # Ignore unnamed pathway groups: they are not suitable gold standards.
        if not true_pathway:
            continue

        node_ids = set(pathway_edges["atlas_source_id"].astype(str))
        node_ids.update(pathway_edges["atlas_target_id"].astype(str))
        node_ids = sorted(node_id for node_id in node_ids if node_id in id_to_pos)

        # Leave-one-out requires at least two visible pathway compounds.
        if len(node_ids) < 3:
            continue

        # Collect all pathway memberships for each compound so the CSV retains
        # the biological ambiguity rather than silently choosing one.
        for hidden_id in node_ids:
            hidden_pos = id_to_pos[hidden_id]
            hidden_row = chemistry.iloc[hidden_pos]

            hidden_plantcyc_id, hidden_plantcyc_row = plantcyc_metadata_for_atlas_node(
                hidden_id,
                pathway_edges,
                plantcyc_reference,
            )

            memberships = set()
            membership_ids = set()
            touching = working.loc[
                working["atlas_source_id"].astype(str).eq(hidden_id)
                | working["atlas_target_id"].astype(str).eq(hidden_id)
            ]
            for _, membership_edge in touching.iterrows():
                p_name = str(membership_edge.get("pathway", "")).strip()
                p_id = str(membership_edge.get("pathway_id", "")).strip()
                if p_name:
                    memberships.add(p_name)
                if p_id:
                    membership_ids.add(p_id)

            trials.append(
                {
                    "true_pathway": true_pathway,
                    "true_pathway_id": true_pathway_id,
                    "hidden_id": hidden_id,
                    "hidden_plantcyc_id": hidden_plantcyc_id,
                    "hidden_pos": hidden_pos,
                    "hidden_name": choose_metadata_value(
                        hidden_plantcyc_row, hidden_row, "name"
                    ),
                    "hidden_class": choose_metadata_value(
                        hidden_plantcyc_row, hidden_row, "class"
                    ),
                    "hidden_superclass": choose_metadata_value(
                        hidden_plantcyc_row, hidden_row, "superclass"
                    ),
                    "hidden_types": choose_metadata_value(
                        hidden_plantcyc_row, hidden_row, "types"
                    ),
                    "hidden_classification_source": choose_metadata_value(
                        hidden_plantcyc_row, hidden_row, "classification_source"
                    ),
                    "hidden_database_pathway": choose_metadata_value(
                        hidden_plantcyc_row, hidden_row, "pathway"
                    ),
                    "hidden_pathway_memberships": "|".join(sorted(memberships)),
                    "hidden_pathway_ids": "|".join(sorted(membership_ids)),
                    "pathway_node_ids": node_ids,
                }
            )

    return trials


def pathway_leave_one_out_benchmark(
    chemistry: pd.DataFrame,
    fingerprints: list[Any],
    resolved_edges: pd.DataFrame,
    pathway_name: str,
    max_trials: int,
    random_seed: int = 42,
    plantcyc_reference: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """
    Pathway-aware leave-one-out benchmark for the baseline structural engine.

    Each trial hides one known metabolite from ONE real PlantCyc pathway and
    ranks the complete chemical database by maximum Morgan/Tanimoto similarity
    to the remaining visible compounds from THAT SAME pathway.

    This preserves the gold-standard PlantCyc context and avoids the previous
    behavior where "All curated pathways" merged thousands of pathway compounds
    into one biologically meaningless context.
    """
    benchmark_trials = build_benchmark_trials(
        resolved_edges=resolved_edges,
        chemistry=chemistry,
        pathway_name=pathway_name,
        plantcyc_reference=plantcyc_reference,
    )

    if not benchmark_trials:
        raise ValueError(
            "No eligible PlantCyc pathways with at least 3 resolved compounds "
            "were found for the selected benchmark."
        )

    rng = np.random.default_rng(random_seed)
    if max_trials < len(benchmark_trials):
        selected_indices = rng.choice(
            len(benchmark_trials),
            size=max_trials,
            replace=False,
        )
        benchmark_trials = [benchmark_trials[int(i)] for i in selected_indices]

    id_to_pos = {
        str(record_id): pos
        for pos, record_id in enumerate(chemistry["record_id"].astype(str))
    }
    n_candidates_total = len(chemistry)
    trial_rows: list[dict[str, Any]] = []

    for trial_number, trial in enumerate(benchmark_trials, start=1):
        hidden_id = str(trial["hidden_id"])
        hidden_pos = int(trial["hidden_pos"])
        pathway_nodes = list(trial["pathway_node_ids"])

        visible_ids = [node_id for node_id in pathway_nodes if node_id != hidden_id]
        visible_positions = [
            id_to_pos[node_id]
            for node_id in visible_ids
            if node_id in id_to_pos
        ]

        if len(visible_positions) < 2:
            continue

        # Baseline v1 score: best similarity to any visible metabolite in the
        # SAME curated PlantCyc pathway.
        best_scores = np.zeros(n_candidates_total, dtype=float)
        best_seed_positions = np.full(n_candidates_total, -1, dtype=int)

        for seed_pos in visible_positions:
            similarities = np.asarray(
                DataStructs.BulkTanimotoSimilarity(
                    fingerprints[seed_pos],
                    fingerprints,
                ),
                dtype=float,
            )
            improved = similarities > best_scores
            best_scores[improved] = similarities[improved]
            best_seed_positions[improved] = seed_pos

        # Visible gold-standard pathway compounds are context, not candidates.
        best_scores[np.asarray(visible_positions, dtype=int)] = -np.inf

        candidate_order = np.argsort(best_scores)[::-1]
        hidden_rank_array = np.where(candidate_order == hidden_pos)[0]
        rank = (
            int(hidden_rank_array[0]) + 1
            if len(hidden_rank_array)
            else n_candidates_total
        )

        hidden_score = float(best_scores[hidden_pos])
        nearest_seed_pos = int(best_seed_positions[hidden_pos])
        nearest_seed_id = (
            str(chemistry.iloc[nearest_seed_pos]["record_id"])
            if nearest_seed_pos >= 0
            else ""
        )
        nearest_row = (
            chemistry.iloc[nearest_seed_pos]
            if nearest_seed_pos >= 0
            else None
        )
        hidden_row = chemistry.iloc[hidden_pos]

        relationship = ""
        mass_delta = np.nan
        if nearest_row is not None:
            relationship, mass_delta = infer_transformation(
                safe_float(nearest_row.get("exact_mass", 0.0)),
                safe_float(hidden_row.get("exact_mass", 0.0)),
                tolerance=0.040,
            )

        effective_universe = n_candidates_total - len(visible_positions)

        trial_rows.append(
            {
                "trial": trial_number,
                # Gold-standard pathway context
                "true_pathway": trial["true_pathway"],
                "true_pathway_id": trial["true_pathway_id"],

                # Hidden metabolite metadata
                "hidden_id": hidden_id,
                "hidden_name": trial["hidden_name"],
                "hidden_class": trial["hidden_class"],
                "hidden_superclass": trial["hidden_superclass"],
                "hidden_database_pathway": trial["hidden_database_pathway"],
                "hidden_pathway_memberships": trial["hidden_pathway_memberships"],
                "hidden_pathway_ids": trial["hidden_pathway_ids"],

                # Nearest visible pathway metabolite
                "nearest_visible_id": nearest_seed_id,
                "nearest_visible_name": (
                    str(nearest_row.get("name", ""))
                    if nearest_row is not None
                    else ""
                ),
                "nearest_visible_class": (
                    str(nearest_row.get("class", ""))
                    if nearest_row is not None
                    else ""
                ),
                "nearest_visible_superclass": (
                    str(nearest_row.get("superclass", ""))
                    if nearest_row is not None
                    else ""
                ),
                "nearest_visible_types": (
                    str(nearest_row.get("types", ""))
                    if nearest_row is not None
                    else ""
                ),
                "nearest_visible_classification_source": (
                    str(nearest_row.get("classification_source", ""))
                    if nearest_row is not None
                    else ""
                ),

                # Baseline ranking evidence
                "similarity": hidden_score,
                "predicted_relationship": relationship,
                "mass_delta": mass_delta,
                "rank": rank,
                "reciprocal_rank": 1.0 / rank if rank > 0 else 0.0,
                "recall_at_5": int(rank <= 5),
                "recall_at_10": int(rank <= 10),
                "recall_at_20": int(rank <= 20),
                "rank_percentile": 1.0
                - ((rank - 1) / max(effective_universe - 1, 1)),
                "candidate_universe": effective_universe,
                "visible_pathway_compounds": len(visible_positions),
                "gold_standard_pathway_compounds": len(pathway_nodes),
            }
        )

    results = pd.DataFrame(trial_rows)
    if results.empty:
        raise ValueError("No benchmark trials could be completed.")

    summary = {
        "trials": float(len(results)),
        "pathways_tested": float(results["true_pathway"].nunique()),
        "unique_hidden_compounds": float(results["hidden_id"].nunique()),
        "recall_at_5": float(results["recall_at_5"].mean()),
        "recall_at_10": float(results["recall_at_10"].mean()),
        "recall_at_20": float(results["recall_at_20"].mean()),
        "mrr": float(results["reciprocal_rank"].mean()),
        "median_rank": float(results["rank"].median()),
        "mean_rank": float(results["rank"].mean()),
        "median_similarity": float(results["similarity"].median()),
        "median_rank_percentile": float(results["rank_percentile"].median()),
    }
    return results, summary

def _normalized_text_array(series: pd.Series) -> np.ndarray:
    return series.fillna("").astype(str).str.strip().str.casefold().to_numpy(dtype=object)


def class_context_vector(
    chemistry: pd.DataFrame,
    seed_row: pd.Series,
) -> np.ndarray:
    """Score candidate class compatibility with one visible pathway metabolite."""
    n = len(chemistry)
    score = np.zeros(n, dtype=float)

    seed_class = str(seed_row.get("class", "")).strip().casefold()
    seed_super = str(seed_row.get("superclass", "")).strip().casefold()

    if seed_super and "superclass" in chemistry.columns:
        candidate_super = _normalized_text_array(chemistry["superclass"])
        score[candidate_super == seed_super] = np.maximum(
            score[candidate_super == seed_super], 0.70
        )

    if seed_class and "class" in chemistry.columns:
        candidate_class = _normalized_text_array(chemistry["class"])
        score[candidate_class == seed_class] = 1.0

    return score


def transformation_context_vector(
    candidate_masses: np.ndarray,
    seed_mass: float,
    tolerance: float = 0.040,
) -> np.ndarray:
    """Continuous 0–1 support for a known mass-difference transformation."""
    if not np.isfinite(seed_mass) or seed_mass <= 0:
        return np.zeros(len(candidate_masses), dtype=float)

    deltas = np.abs(candidate_masses - seed_mass)
    known = np.asarray([mass for mass, _ in TRANSFORMATIONS], dtype=float)
    errors = np.min(np.abs(deltas[:, None] - known[None, :]), axis=1)
    score = np.clip(1.0 - (errors / max(tolerance, 1e-9)), 0.0, 1.0)
    score[~np.isfinite(candidate_masses)] = 0.0
    return score


def derive_classification_from_plantcyc_row(
    row: pd.Series | dict[str, Any],
) -> tuple[str, str, str]:
    """
    Derive usable Atlas class/superclass directly from PlantCyc metadata.

    Priority:
      class      = existing class > informative PlantCyc TYPES parent
      superclass = existing superclass > conservative Atlas inference from
                   TYPES + pathway + compound name

    The provenance string makes derived values explicit.
    """
    raw_class = str(row.get("class", "")).strip()
    raw_super = str(row.get("superclass", "")).strip()
    types_value = str(row.get("types", "")).strip()
    pathway_value = str(row.get("pathway", "")).strip()
    name_value = str(row.get("name", "")).strip()
    source_parts: list[str] = []

    if raw_class and raw_class.lower() != "nan":
        class_value = raw_class
        source_parts.append("existing class")
    else:
        class_value = plantcyc_class_from_types(types_value)
        if class_value:
            source_parts.append("PlantCyc TYPES")

    if raw_super and raw_super.lower() != "nan":
        superclass_value = raw_super
        source_parts.append("existing superclass")
    else:
        superclass_value = infer_broad_superclass(
            types_value,
            pathway_value,
            name_value,
        )
        if superclass_value:
            source_parts.append("Atlas heuristic from PlantCyc TYPES/pathway")

    return class_value, superclass_value, "|".join(source_parts)


def enrich_benchmark_chemistry_from_plantcyc(
    chemistry: pd.DataFrame,
    resolved_edges: pd.DataFrame,
    plantcyc_reference: pd.DataFrame | None,
) -> pd.DataFrame:
    """
    Fill missing TYPES/class/superclass on Atlas chemistry rows directly from
    their original PlantCyc endpoint IDs.

    This is used by Engine v2b only. v1 and v2a remain unchanged/frozen.
    """
    out = chemistry.copy()
    for col in ["types", "class", "superclass", "classification_source", "plantcyc_id"]:
        if col not in out.columns:
            out[col] = ""

    if (
        plantcyc_reference is None
        or plantcyc_reference.empty
        or resolved_edges is None
        or resolved_edges.empty
    ):
        return out

    ref = plantcyc_reference.copy()
    ref_lookup = {
        str(row["record_id"]): row
        for _, row in ref.iterrows()
        if str(row.get("record_id", "")).strip()
    }

    # Map resolved Atlas node -> one or more original PlantCyc frame IDs.
    atlas_to_pc: dict[str, list[str]] = defaultdict(list)
    for _, edge in resolved_edges.iterrows():
        a_src = str(edge.get("atlas_source_id", "")).strip()
        a_tgt = str(edge.get("atlas_target_id", "")).strip()
        p_src = str(edge.get("source_id", "")).strip()
        p_tgt = str(edge.get("target_id", "")).strip()
        if a_src and p_src:
            atlas_to_pc[a_src].append(p_src)
        if a_tgt and p_tgt:
            atlas_to_pc[a_tgt].append(p_tgt)

    record_to_index = {
        str(record_id): idx
        for idx, record_id in zip(out.index, out["record_id"].astype(str))
    }

    for atlas_id, pc_ids in atlas_to_pc.items():
        out_idx = record_to_index.get(atlas_id)
        if out_idx is None:
            continue

        candidates = list(dict.fromkeys(pc_ids))
        pc_row = None
        pc_id = ""
        for candidate in candidates:
            if candidate in ref_lookup:
                pc_row = ref_lookup[candidate]
                pc_id = candidate
                break
        if pc_row is None:
            continue

        out.at[out_idx, "plantcyc_id"] = pc_id

        for field in ["types", "class", "superclass", "classification_source"]:
            current = str(out.at[out_idx, field]).strip()
            incoming = str(pc_row.get(field, "")).strip()
            if (not current or current.lower() == "nan") and incoming and incoming.lower() != "nan":
                out.at[out_idx, field] = incoming

    return out


def enrich_benchmark_chemistry_v2c(
    chemistry: pd.DataFrame,
    resolved_edges: pd.DataFrame,
    plantcyc_reference: pd.DataFrame | None,
) -> pd.DataFrame:
    """
    v2c enrichment.

    Unlike v2b, this does not depend on PlantCyc already containing explicit
    class/superclass columns. It retrieves the original PlantCyc endpoint row
    and derives class/superclass directly from TYPES when necessary.
    """
    out = chemistry.copy()
    for col in [
        "types",
        "class",
        "superclass",
        "classification_source",
        "plantcyc_id",
    ]:
        if col not in out.columns:
            out[col] = ""

    if (
        plantcyc_reference is None
        or plantcyc_reference.empty
        or resolved_edges is None
        or resolved_edges.empty
    ):
        return out

    ref = plantcyc_reference.copy()
    ref_lookup = {
        str(row.get("record_id", "")).strip(): row
        for _, row in ref.iterrows()
        if str(row.get("record_id", "")).strip()
    }

    atlas_to_pc: dict[str, list[str]] = defaultdict(list)
    for _, edge in resolved_edges.iterrows():
        a_src = str(edge.get("atlas_source_id", "")).strip()
        a_tgt = str(edge.get("atlas_target_id", "")).strip()
        p_src = str(edge.get("source_id", "")).strip()
        p_tgt = str(edge.get("target_id", "")).strip()
        if a_src and p_src:
            atlas_to_pc[a_src].append(p_src)
        if a_tgt and p_tgt:
            atlas_to_pc[a_tgt].append(p_tgt)

    record_to_index = {
        str(record_id): idx
        for idx, record_id in zip(out.index, out["record_id"].astype(str))
    }

    for atlas_id, pc_ids in atlas_to_pc.items():
        out_idx = record_to_index.get(atlas_id)
        if out_idx is None:
            continue

        pc_row = None
        pc_id = ""
        for candidate in dict.fromkeys(pc_ids):
            if candidate in ref_lookup:
                pc_row = ref_lookup[candidate]
                pc_id = candidate
                break
        if pc_row is None:
            continue

        out.at[out_idx, "plantcyc_id"] = pc_id

        incoming_types = str(pc_row.get("types", "")).strip()
        if incoming_types and incoming_types.lower() != "nan":
            out.at[out_idx, "types"] = incoming_types

        # Build an enriched PlantCyc row for classification derivation.
        classification_row = pc_row.to_dict()
        classification_row["types"] = incoming_types
        class_value, super_value, provenance = (
            derive_classification_from_plantcyc_row(classification_row)
        )

        # If direct PlantCyc derivation still failed, derive from the Atlas row.
        if not class_value:
            class_value = plantcyc_class_from_types(
                str(out.at[out_idx, "types"]).strip()
            )
            if class_value:
                provenance = (
                    f"{provenance}|Atlas row TYPES"
                    if provenance
                    else "Atlas row TYPES"
                )

        if not super_value:
            super_value = infer_broad_superclass(
                str(out.at[out_idx, "types"]).strip(),
                str(pc_row.get("pathway", "")).strip(),
                str(pc_row.get("name", "")).strip(),
            )
            if super_value:
                tag = "Atlas heuristic from TYPES/pathway"
                provenance = f"{provenance}|{tag}" if provenance else tag

        if class_value:
            out.at[out_idx, "class"] = class_value
        if super_value:
            out.at[out_idx, "superclass"] = super_value
        if provenance:
            out.at[out_idx, "classification_source"] = provenance

    return out


def build_reaction_signature_table(
    chemistry: pd.DataFrame,
    resolved_edges: pd.DataFrame,
    excluded_atlas_id: str | None = None,
) -> pd.DataFrame:
    """
    Convert curated PlantCyc edges into directed chemical-reaction signatures.

    For benchmark honesty, edges touching the masked metabolite are excluded.
    """
    if resolved_edges is None or resolved_edges.empty:
        return pd.DataFrame()

    id_to_pos = {
        str(record_id): pos
        for pos, record_id in enumerate(chemistry["record_id"].astype(str))
    }

    rows: list[dict[str, Any]] = []
    for _, edge in resolved_edges.iterrows():
        source_id = str(edge.get("atlas_source_id", "")).strip()
        target_id = str(edge.get("atlas_target_id", "")).strip()

        if excluded_atlas_id and (
            source_id == excluded_atlas_id or target_id == excluded_atlas_id
        ):
            continue
        if source_id not in id_to_pos or target_id not in id_to_pos:
            continue

        src = chemistry.iloc[id_to_pos[source_id]]
        tgt = chemistry.iloc[id_to_pos[target_id]]
        src_mass = safe_float(src.get("exact_mass", np.nan), np.nan)
        tgt_mass = safe_float(tgt.get("exact_mass", np.nan), np.nan)
        if not np.isfinite(src_mass) or not np.isfinite(tgt_mass):
            continue

        rows.append(
            {
                "signed_mass_delta": tgt_mass - src_mass,
                "source_class": str(src.get("class", "")).strip().casefold(),
                "target_class": str(tgt.get("class", "")).strip().casefold(),
                "source_superclass": str(src.get("superclass", "")).strip().casefold(),
                "target_superclass": str(tgt.get("superclass", "")).strip().casefold(),
                "source_types": str(src.get("types", "")).strip().casefold(),
                "target_types": str(tgt.get("types", "")).strip().casefold(),
                "reaction": str(edge.get("reaction", "")).strip(),
                "reaction_id": str(edge.get("reaction_id", "")).strip(),
                "enzyme": str(edge.get("enzyme", "")).strip(),
                "ec_numbers": str(edge.get("ec_numbers", edge.get("ec_number", ""))).strip(),
                "pathway": str(edge.get("pathway", "")).strip(),
                "pathway_id": str(edge.get("pathway_id", "")).strip(),
            }
        )

    return pd.DataFrame(rows)


def reaction_aware_context_vector(
    chemistry: pd.DataFrame,
    seed_row: pd.Series,
    signatures: pd.DataFrame,
    tolerance: float = REACTION_AWARE_MASS_TOLERANCE,
) -> tuple[np.ndarray, np.ndarray, list[str], list[str], list[str]]:
    """
    Score candidate products relative to one visible seed using reaction patterns.

    Evidence combines:
      70% directed signed-mass-delta agreement with known PlantCyc reactions
      30% agreement with a known class/superclass transition.

    Returns score vectors plus the nearest matching reaction/enzymatic metadata.
    """
    n = len(chemistry)
    zero = np.zeros(n, dtype=float)
    empty = [""] * n
    if signatures is None or signatures.empty:
        return zero, zero.copy(), empty, empty.copy(), empty.copy()

    seed_mass = safe_float(seed_row.get("exact_mass", np.nan), np.nan)
    if not np.isfinite(seed_mass):
        return zero, zero.copy(), empty, empty.copy(), empty.copy()

    candidate_masses = pd.to_numeric(
        chemistry.get("exact_mass", pd.Series(np.nan, index=chemistry.index)),
        errors="coerce",
    ).to_numpy(dtype=float)
    candidate_deltas = candidate_masses - seed_mass

    sig = signatures.loc[
        pd.to_numeric(signatures["signed_mass_delta"], errors="coerce").notna()
    ].copy()
    if sig.empty:
        return zero, zero.copy(), empty, empty.copy(), empty.copy()

    sig["signed_mass_delta"] = pd.to_numeric(
        sig["signed_mass_delta"], errors="coerce"
    ).astype(float)
    sig = sig.sort_values("signed_mass_delta").reset_index(drop=True)
    sig_deltas = sig["signed_mass_delta"].to_numpy(dtype=float)

    # Efficient nearest directed reaction delta using a sorted signature array.
    insert_pos = np.searchsorted(sig_deltas, candidate_deltas)
    left_idx = np.clip(insert_pos - 1, 0, len(sig_deltas) - 1)
    right_idx = np.clip(insert_pos, 0, len(sig_deltas) - 1)
    left_err = np.abs(candidate_deltas - sig_deltas[left_idx])
    right_err = np.abs(candidate_deltas - sig_deltas[right_idx])
    choose_right = right_err < left_err
    nearest_idx = np.where(choose_right, right_idx, left_idx)
    nearest_err = np.where(choose_right, right_err, left_err)

    mass_score = np.clip(
        1.0 - nearest_err / max(tolerance, 1e-9),
        0.0,
        1.0,
    )
    mass_score[~np.isfinite(candidate_deltas)] = 0.0

    seed_class = str(seed_row.get("class", "")).strip().casefold()
    seed_super = str(seed_row.get("superclass", "")).strip().casefold()
    candidate_class = _normalized_text_array(chemistry["class"])
    candidate_super = _normalized_text_array(chemistry["superclass"])

    transition_score = np.zeros(n, dtype=float)

    # Evaluate class transition against the nearest reaction signature.
    nearest_source_class = sig.iloc[nearest_idx]["source_class"].to_numpy(dtype=object)
    nearest_target_class = sig.iloc[nearest_idx]["target_class"].to_numpy(dtype=object)
    nearest_source_super = sig.iloc[nearest_idx]["source_superclass"].to_numpy(dtype=object)
    nearest_target_super = sig.iloc[nearest_idx]["target_superclass"].to_numpy(dtype=object)

    if seed_class:
        exact_class = (
            (nearest_source_class == seed_class)
            & (nearest_target_class == candidate_class)
            & (candidate_class != "")
        )
        transition_score[exact_class] = 1.0

    if seed_super:
        exact_super = (
            (nearest_source_super == seed_super)
            & (nearest_target_super == candidate_super)
            & (candidate_super != "")
        )
        transition_score[exact_super] = np.maximum(
            transition_score[exact_super], 0.70
        )

    reaction_score = mass_score * (0.70 + 0.30 * transition_score)

    nearest_reaction = sig.iloc[nearest_idx]["reaction"].fillna("").astype(str).tolist()
    nearest_enzyme = sig.iloc[nearest_idx]["enzyme"].fillna("").astype(str).tolist()
    nearest_ec = sig.iloc[nearest_idx]["ec_numbers"].fillna("").astype(str).tolist()

    # Do not report a reaction label when mass compatibility is absent.
    for i in range(n):
        if mass_score[i] <= 0:
            nearest_reaction[i] = ""
            nearest_enzyme[i] = ""
            nearest_ec[i] = ""

    return reaction_score, transition_score, nearest_reaction, nearest_enzyme, nearest_ec


def _types_token_set(value: Any) -> set[str]:
    return {
        token.strip().casefold()
        for token in split_pipe_values(value)
        if token.strip()
    }


def _reaction_context_quality(
    reaction: str,
    reaction_id: str,
    enzyme: str,
    ec_numbers: str,
) -> float:
    """
    Quality of the reaction annotation itself.

    A curated reaction ID is useful; enzyme/EC metadata provides additional
    biochemical specificity. Missing metadata is not treated as impossible,
    but receives less support.
    """
    reaction = str(reaction).strip()
    reaction_id = str(reaction_id).strip()
    enzyme = str(enzyme).strip()
    ec_numbers = str(ec_numbers).strip()

    score = 0.40
    if reaction and reaction.casefold() != "biosynthetic reaction":
        score = max(score, 0.60)
    if reaction_id:
        score = max(score, 0.75)
    if enzyme:
        score = max(score, 0.90)
    if ec_numbers:
        score = 1.00
    return score


def reaction_aware_conditioned_vector(
    chemistry: pd.DataFrame,
    seed_row: pd.Series,
    signatures: pd.DataFrame,
    tolerance: float = REACTION_AWARE_MASS_TOLERANCE,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    list[str],
    list[str],
    list[str],
]:
    """
    Chemically conditioned reaction-aware evidence for Engine v2c.

    S_reaction =
        S_delta_m
        × S_direction
        × S_chemical_transition
        × S_reaction_context

    Key behavior:
    - a perfect mass difference is insufficient by itself;
    - chemically incompatible class/superclass transitions collapse the score;
    - when detailed class information is unavailable, TYPES overlap can rescue
      a transition with reduced support;
    - only directed PlantCyc reaction signatures are considered.
    """
    n = len(chemistry)
    zeros = np.zeros(n, dtype=float)
    empty = [""] * n
    if signatures is None or signatures.empty:
        return (
            zeros, zeros.copy(), zeros.copy(), zeros.copy(), zeros.copy(),
            empty, empty.copy(), empty.copy()
        )

    seed_mass = safe_float(seed_row.get("exact_mass", np.nan), np.nan)
    if not np.isfinite(seed_mass):
        return (
            zeros, zeros.copy(), zeros.copy(), zeros.copy(), zeros.copy(),
            empty, empty.copy(), empty.copy()
        )

    sig = signatures.copy()
    sig["signed_mass_delta"] = pd.to_numeric(
        sig["signed_mass_delta"], errors="coerce"
    )
    sig = sig.loc[sig["signed_mass_delta"].notna()].copy()
    if sig.empty:
        return (
            zeros, zeros.copy(), zeros.copy(), zeros.copy(), zeros.copy(),
            empty, empty.copy(), empty.copy()
        )

    sig = sig.sort_values("signed_mass_delta").reset_index(drop=True)
    sig_deltas = sig["signed_mass_delta"].to_numpy(dtype=float)

    candidate_masses = pd.to_numeric(
        chemistry.get("exact_mass", pd.Series(np.nan, index=chemistry.index)),
        errors="coerce",
    ).to_numpy(dtype=float)
    candidate_deltas = candidate_masses - seed_mass

    candidate_class = _normalized_text_array(chemistry["class"])
    candidate_super = _normalized_text_array(chemistry["superclass"])
    candidate_types = [
        _types_token_set(value)
        for value in chemistry.get(
            "types", pd.Series("", index=chemistry.index)
        )
    ]

    seed_class = str(seed_row.get("class", "")).strip().casefold()
    seed_super = str(seed_row.get("superclass", "")).strip().casefold()
    seed_types = _types_token_set(seed_row.get("types", ""))

    best_score = np.zeros(n, dtype=float)
    best_mass = np.zeros(n, dtype=float)
    best_direction = np.zeros(n, dtype=float)
    best_transition = np.zeros(n, dtype=float)
    best_context = np.zeros(n, dtype=float)
    best_reaction = np.asarray([""] * n, dtype=object)
    best_enzyme = np.asarray([""] * n, dtype=object)
    best_ec = np.asarray([""] * n, dtype=object)

    # Search a small window of nearby directed mass signatures rather than only
    # the single nearest mass delta. This allows a slightly less exact but
    # chemically coherent reaction to outrank an incompatible exact delta.
    insert_pos = np.searchsorted(sig_deltas, candidate_deltas)
    offsets = [-4, -3, -2, -1, 0, 1, 2, 3, 4]

    for offset in offsets:
        sig_idx = np.clip(insert_pos + offset, 0, len(sig) - 1)
        rows = sig.iloc[sig_idx]

        matched_delta = rows["signed_mass_delta"].to_numpy(dtype=float)
        error = np.abs(candidate_deltas - matched_delta)
        mass_score = np.clip(
            1.0 - error / max(tolerance, 1e-9),
            0.0,
            1.0,
        )
        mass_score[~np.isfinite(candidate_deltas)] = 0.0

        # Explicit direction factor. Same signed direction = 1; opposite = 0.
        direction_score = np.where(
            np.sign(candidate_deltas) == np.sign(matched_delta),
            1.0,
            0.0,
        )
        zero_direction = (
            np.abs(candidate_deltas) < 1e-12
        ) & (np.abs(matched_delta) < 1e-12)
        direction_score[zero_direction] = 1.0

        src_class = rows["source_class"].fillna("").astype(str).to_numpy(dtype=object)
        tgt_class = rows["target_class"].fillna("").astype(str).to_numpy(dtype=object)
        src_super = rows["source_superclass"].fillna("").astype(str).to_numpy(dtype=object)
        tgt_super = rows["target_superclass"].fillna("").astype(str).to_numpy(dtype=object)
        src_types = rows["source_types"].fillna("").astype(str).to_numpy(dtype=object)
        tgt_types = rows["target_types"].fillna("").astype(str).to_numpy(dtype=object)

        transition_score = np.zeros(n, dtype=float)

        # Exact class transition: strongest evidence.
        if seed_class:
            class_match = (
                (src_class == seed_class)
                & (candidate_class == tgt_class)
                & (candidate_class != "")
                & (tgt_class != "")
            )
            transition_score[class_match] = 1.0

        # Superclass transition: strong but broader evidence.
        if seed_super:
            super_match = (
                (src_super == seed_super)
                & (candidate_super == tgt_super)
                & (candidate_super != "")
                & (tgt_super != "")
            )
            transition_score[super_match] = np.maximum(
                transition_score[super_match], 0.80
            )

        # TYPES transition: used when class/superclass are absent or coarse.
        for i in range(n):
            if transition_score[i] >= 0.80:
                continue
            sig_src_types = _types_token_set(src_types[i])
            sig_tgt_types = _types_token_set(tgt_types[i])
            if not seed_types or not candidate_types[i]:
                continue

            source_overlap = len(seed_types & sig_src_types)
            target_overlap = len(candidate_types[i] & sig_tgt_types)
            if source_overlap and target_overlap:
                transition_score[i] = max(transition_score[i], 0.65)

        # If both sides are chemically annotated and conflict, remain zero.
        # If one/both sides have insufficient classification, assign only weak
        # "unknown transition" support rather than treating it as compatible.
        for i in range(n):
            if transition_score[i] > 0:
                continue

            seed_has_chem = bool(seed_class or seed_super or seed_types)
            candidate_has_chem = bool(
                candidate_class[i]
                or candidate_super[i]
                or candidate_types[i]
            )
            signature_has_chem = bool(
                src_class[i]
                or tgt_class[i]
                or src_super[i]
                or tgt_super[i]
                or src_types[i]
                or tgt_types[i]
            )

            if not (seed_has_chem and candidate_has_chem and signature_has_chem):
                transition_score[i] = 0.20

        context_score = np.asarray(
            [
                _reaction_context_quality(
                    reaction,
                    reaction_id,
                    enzyme,
                    ec,
                )
                for reaction, reaction_id, enzyme, ec in zip(
                    rows["reaction"].fillna("").astype(str),
                    rows["reaction_id"].fillna("").astype(str),
                    rows["enzyme"].fillna("").astype(str),
                    rows["ec_numbers"].fillna("").astype(str),
                )
            ],
            dtype=float,
        )

        reaction_score = (
            mass_score
            * direction_score
            * transition_score
            * context_score
        )

        improved = reaction_score > best_score
        best_score[improved] = reaction_score[improved]
        best_mass[improved] = mass_score[improved]
        best_direction[improved] = direction_score[improved]
        best_transition[improved] = transition_score[improved]
        best_context[improved] = context_score[improved]

        reaction_arr = rows["reaction"].fillna("").astype(str).to_numpy(dtype=object)
        enzyme_arr = rows["enzyme"].fillna("").astype(str).to_numpy(dtype=object)
        ec_arr = rows["ec_numbers"].fillna("").astype(str).to_numpy(dtype=object)
        best_reaction[improved] = reaction_arr[improved]
        best_enzyme[improved] = enzyme_arr[improved]
        best_ec[improved] = ec_arr[improved]

    return (
        best_score,
        best_mass,
        best_direction,
        best_transition,
        best_context,
        best_reaction.tolist(),
        best_enzyme.tolist(),
        best_ec.tolist(),
    )


def pathway_leave_one_out_benchmark_v2c(
    chemistry: pd.DataFrame,
    fingerprints: list[Any],
    resolved_edges: pd.DataFrame,
    pathway_name: str,
    max_trials: int,
    random_seed: int = 42,
    plantcyc_reference: pd.DataFrame | None = None,
    weights: dict[str, float] | None = None,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """
    Engine v2c.

    Structure + fixed PlantCyc TYPES/class/superclass + chemically conditioned
    reaction-aware evidence. Gold-standard edges touching the hidden compound
    remain excluded exactly as in v2b.
    """
    weights = weights or ENGINE_V2C_WEIGHTS

    enriched = enrich_benchmark_chemistry_v2c(
        chemistry,
        resolved_edges,
        plantcyc_reference,
    )

    trials = build_benchmark_trials(
        resolved_edges=resolved_edges,
        chemistry=enriched,
        pathway_name=pathway_name,
        plantcyc_reference=plantcyc_reference,
    )
    if not trials:
        raise ValueError("No eligible PlantCyc pathways for Engine v2c benchmark.")

    rng = np.random.default_rng(random_seed)
    if max_trials < len(trials):
        selected_indices = rng.choice(len(trials), size=max_trials, replace=False)
        trials = [trials[int(i)] for i in selected_indices]

    id_to_pos = {
        str(record_id): pos
        for pos, record_id in enumerate(enriched["record_id"].astype(str))
    }
    n_candidates = len(enriched)
    rows: list[dict[str, Any]] = []

    for trial_number, trial in enumerate(trials, start=1):
        hidden_id = str(trial["hidden_id"])
        hidden_pos = int(trial["hidden_pos"])
        pathway_nodes = list(trial["pathway_node_ids"])

        visible_ids = [x for x in pathway_nodes if x != hidden_id]
        visible_positions = [id_to_pos[x] for x in visible_ids if x in id_to_pos]
        if len(visible_positions) < 2:
            continue

        signatures = build_reaction_signature_table(
            enriched,
            resolved_edges,
            excluded_atlas_id=hidden_id,
        )

        best_total = np.full(n_candidates, -np.inf, dtype=float)
        best_structure = np.zeros(n_candidates, dtype=float)
        best_class = np.zeros(n_candidates, dtype=float)
        best_reaction = np.zeros(n_candidates, dtype=float)
        best_mass = np.zeros(n_candidates, dtype=float)
        best_direction = np.zeros(n_candidates, dtype=float)
        best_transition = np.zeros(n_candidates, dtype=float)
        best_context = np.zeros(n_candidates, dtype=float)
        best_seed_positions = np.full(n_candidates, -1, dtype=int)
        best_reaction_name = np.asarray([""] * n_candidates, dtype=object)
        best_enzyme = np.asarray([""] * n_candidates, dtype=object)
        best_ec = np.asarray([""] * n_candidates, dtype=object)

        for seed_pos in visible_positions:
            similarities = np.asarray(
                DataStructs.BulkTanimotoSimilarity(
                    fingerprints[seed_pos], fingerprints
                ),
                dtype=float,
            )
            class_scores = class_context_vector(
                enriched,
                enriched.iloc[seed_pos],
            )
            (
                reaction_scores,
                mass_scores,
                direction_scores,
                transition_scores,
                context_scores,
                reaction_names,
                enzyme_names,
                ec_numbers,
            ) = reaction_aware_conditioned_vector(
                enriched,
                enriched.iloc[seed_pos],
                signatures,
                tolerance=REACTION_AWARE_MASS_TOLERANCE,
            )

            total = (
                weights["structure"] * similarities
                + weights["class_context"] * class_scores
                + weights["reaction_context"] * reaction_scores
            )

            improved = total > best_total
            best_total[improved] = total[improved]
            best_structure[improved] = similarities[improved]
            best_class[improved] = class_scores[improved]
            best_reaction[improved] = reaction_scores[improved]
            best_mass[improved] = mass_scores[improved]
            best_direction[improved] = direction_scores[improved]
            best_transition[improved] = transition_scores[improved]
            best_context[improved] = context_scores[improved]
            best_seed_positions[improved] = seed_pos

            reaction_arr = np.asarray(reaction_names, dtype=object)
            enzyme_arr = np.asarray(enzyme_names, dtype=object)
            ec_arr = np.asarray(ec_numbers, dtype=object)
            best_reaction_name[improved] = reaction_arr[improved]
            best_enzyme[improved] = enzyme_arr[improved]
            best_ec[improved] = ec_arr[improved]

        best_total[np.asarray(visible_positions, dtype=int)] = -np.inf

        order = np.argsort(best_total)[::-1]
        rank_array = np.where(order == hidden_pos)[0]
        rank = int(rank_array[0]) + 1 if len(rank_array) else n_candidates

        seed_pos = int(best_seed_positions[hidden_pos])
        nearest_row = enriched.iloc[seed_pos] if seed_pos >= 0 else None
        hidden_row = enriched.iloc[hidden_pos]
        effective_universe = n_candidates - len(visible_positions)

        rows.append(
            {
                "trial": trial_number,
                "true_pathway": trial["true_pathway"],
                "true_pathway_id": trial["true_pathway_id"],
                "hidden_id": hidden_id,
                "hidden_plantcyc_id": trial.get("hidden_plantcyc_id", ""),
                "hidden_name": trial["hidden_name"],
                "hidden_types": str(hidden_row.get("types", "")),
                "hidden_class": str(hidden_row.get("class", "")),
                "hidden_superclass": str(hidden_row.get("superclass", "")),
                "hidden_classification_source": str(
                    hidden_row.get("classification_source", "")
                ),
                "nearest_visible_id_v2c": (
                    str(nearest_row.get("record_id", ""))
                    if nearest_row is not None else ""
                ),
                "nearest_visible_name_v2c": (
                    str(nearest_row.get("name", ""))
                    if nearest_row is not None else ""
                ),
                "v2c_score": float(best_total[hidden_pos]),
                "v2c_structure_score": float(best_structure[hidden_pos]),
                "v2c_class_score": float(best_class[hidden_pos]),
                "v2c_reaction_score": float(best_reaction[hidden_pos]),
                "v2c_mass_score": float(best_mass[hidden_pos]),
                "v2c_direction_score": float(best_direction[hidden_pos]),
                "v2c_chemical_transition_score": float(
                    best_transition[hidden_pos]
                ),
                "v2c_reaction_context_score": float(
                    best_context[hidden_pos]
                ),
                "v2c_reaction_match": str(best_reaction_name[hidden_pos]),
                "v2c_enzyme_match": str(best_enzyme[hidden_pos]),
                "v2c_ec_match": str(best_ec[hidden_pos]),
                "rank_v2c": rank,
                "reciprocal_rank_v2c": 1.0 / rank if rank > 0 else 0.0,
                "recall_at_5_v2c": int(rank <= 5),
                "recall_at_10_v2c": int(rank <= 10),
                "recall_at_20_v2c": int(rank <= 20),
                "rank_percentile_v2c": 1.0
                - ((rank - 1) / max(effective_universe - 1, 1)),
                "candidate_universe": effective_universe,
                "visible_pathway_compounds": len(visible_positions),
                "reaction_signatures_available": len(signatures),
            }
        )

    results = pd.DataFrame(rows)
    if results.empty:
        raise ValueError("No Engine v2c benchmark trials could be completed.")

    summary = {
        "trials": float(len(results)),
        "pathways_tested": float(results["true_pathway"].nunique()),
        "recall_at_5": float(results["recall_at_5_v2c"].mean()),
        "recall_at_10": float(results["recall_at_10_v2c"].mean()),
        "recall_at_20": float(results["recall_at_20_v2c"].mean()),
        "mrr": float(results["reciprocal_rank_v2c"].mean()),
        "median_rank": float(results["rank_v2c"].median()),
        "mean_rank": float(results["rank_v2c"].mean()),
        "median_score": float(results["v2c_score"].median()),
        "median_class": float(results["v2c_class_score"].median()),
        "median_reaction": float(results["v2c_reaction_score"].median()),
        "median_mass": float(results["v2c_mass_score"].median()),
        "median_direction": float(results["v2c_direction_score"].median()),
        "median_transition": float(
            results["v2c_chemical_transition_score"].median()
        ),
        "median_reaction_context": float(
            results["v2c_reaction_context_score"].median()
        ),
        "classified_hidden_fraction": float(
            results["hidden_class"]
            .fillna("").astype(str).str.strip().ne("").mean()
        ),
        "superclass_hidden_fraction": float(
            results["hidden_superclass"]
            .fillna("").astype(str).str.strip().ne("").mean()
        ),
        "types_hidden_fraction": float(
            results["hidden_types"]
            .fillna("").astype(str).str.strip().ne("").mean()
        ),
    }
    return results, summary


def hierarchical_chemical_context_vector_v2d(
    chemistry: pd.DataFrame,
    seed_row: pd.Series,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Hierarchical chemical-context evidence for v2d.

    Returns:
      score          : compatibility strength
      availability   : whether enough metadata exists to judge compatibility
      state          : compatible / partial / unknown / incompatible

    Missing metadata is explicitly UNKNOWN, never silently INCOMPATIBLE.
    """
    n = len(chemistry)
    scores = np.full(n, CHEMICAL_UNKNOWN, dtype=float)
    availability = np.zeros(n, dtype=float)
    states = np.asarray(["unknown"] * n, dtype=object)

    seed_class = str(seed_row.get("class", "")).strip().casefold()
    seed_super = str(seed_row.get("superclass", "")).strip().casefold()
    seed_types = _types_token_set(seed_row.get("types", ""))

    candidate_class = _normalized_text_array(chemistry["class"])
    candidate_super = _normalized_text_array(chemistry["superclass"])
    candidate_types = [
        _types_token_set(v)
        for v in chemistry.get("types", pd.Series("", index=chemistry.index))
    ]

    seed_has_metadata = bool(seed_class or seed_super or seed_types)

    for i in range(n):
        cand_has_metadata = bool(
            candidate_class[i] or candidate_super[i] or candidate_types[i]
        )

        if not seed_has_metadata or not cand_has_metadata:
            # Unknown: no negative inference from absent ontology metadata.
            scores[i] = CHEMICAL_UNKNOWN
            availability[i] = 0.0
            states[i] = "unknown"
            continue

        availability[i] = 1.0

        if seed_class and candidate_class[i] and seed_class == candidate_class[i]:
            scores[i] = CHEMICAL_COMPATIBLE
            states[i] = "compatible"
            continue

        if seed_super and candidate_super[i] and seed_super == candidate_super[i]:
            scores[i] = 0.85
            states[i] = "compatible"
            continue

        overlap = seed_types & candidate_types[i]
        if overlap:
            # Exact ontology-parent overlap is useful, but TYPES can contain
            # heterogeneous ontology levels, so keep it below an exact class match.
            scores[i] = CHEMICAL_PARTIAL
            states[i] = "partial"
            continue

        # If both have chemical metadata but none agrees, this is explicit
        # negative evidence rather than missing evidence.
        scores[i] = CHEMICAL_INCOMPATIBLE
        states[i] = "incompatible"

    return scores, availability, states.tolist()


def reaction_aware_ternary_vector_v2d(
    chemistry: pd.DataFrame,
    seed_row: pd.Series,
    signatures: pd.DataFrame,
    tolerance: float = REACTION_AWARE_MASS_TOLERANCE,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray,
    list[str], list[str], list[str], list[str]
]:
    """
    Reaction-aware v2d evidence.

    Sreaction = SΔm × Sdirection × Schemical_transition × Sreaction_context

    Crucially:
      compatible   -> strong transition factor
      unknown      -> non-zero neutral factor, but reaction evidence is marked
                      only partially available
      incompatible -> near-zero transition factor

    A mass difference alone therefore cannot create strong support.
    """
    n = len(chemistry)
    zeros = np.zeros(n, dtype=float)
    empty = [""] * n

    if signatures is None or signatures.empty:
        return (
            zeros, zeros.copy(), zeros.copy(),
            np.full(n, CHEMICAL_UNKNOWN), zeros.copy(), zeros.copy(),
            ["unknown"] * n, empty, empty.copy(), empty.copy()
        )

    seed_mass = safe_float(seed_row.get("exact_mass", np.nan), np.nan)
    if not np.isfinite(seed_mass):
        return (
            zeros, zeros.copy(), zeros.copy(),
            np.full(n, CHEMICAL_UNKNOWN), zeros.copy(), zeros.copy(),
            ["unknown"] * n, empty, empty.copy(), empty.copy()
        )

    sig = signatures.copy()
    sig["signed_mass_delta"] = pd.to_numeric(
        sig["signed_mass_delta"], errors="coerce"
    )
    sig = sig.loc[sig["signed_mass_delta"].notna()].copy()
    if sig.empty:
        return (
            zeros, zeros.copy(), zeros.copy(),
            np.full(n, CHEMICAL_UNKNOWN), zeros.copy(), zeros.copy(),
            ["unknown"] * n, empty, empty.copy(), empty.copy()
        )

    sig = sig.sort_values("signed_mass_delta").reset_index(drop=True)
    sig_deltas = sig["signed_mass_delta"].to_numpy(dtype=float)

    candidate_masses = pd.to_numeric(
        chemistry.get("exact_mass", pd.Series(np.nan, index=chemistry.index)),
        errors="coerce",
    ).to_numpy(dtype=float)
    candidate_deltas = candidate_masses - seed_mass

    candidate_class = _normalized_text_array(chemistry["class"])
    candidate_super = _normalized_text_array(chemistry["superclass"])
    candidate_types = [
        _types_token_set(v)
        for v in chemistry.get("types", pd.Series("", index=chemistry.index))
    ]

    seed_class = str(seed_row.get("class", "")).strip().casefold()
    seed_super = str(seed_row.get("superclass", "")).strip().casefold()
    seed_types = _types_token_set(seed_row.get("types", ""))

    best_score = np.zeros(n, dtype=float)
    best_mass = np.zeros(n, dtype=float)
    best_direction = np.zeros(n, dtype=float)
    best_transition = np.full(n, CHEMICAL_UNKNOWN, dtype=float)
    best_context = np.zeros(n, dtype=float)
    best_availability = np.zeros(n, dtype=float)
    best_state = np.asarray(["unknown"] * n, dtype=object)
    best_reaction = np.asarray([""] * n, dtype=object)
    best_enzyme = np.asarray([""] * n, dtype=object)
    best_ec = np.asarray([""] * n, dtype=object)

    insert_pos = np.searchsorted(sig_deltas, candidate_deltas)

    # Search nearby reaction signatures. A chemically coherent signature can
    # beat a slightly closer but chemically incompatible mass match.
    for offset in [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5]:
        sig_idx = np.clip(insert_pos + offset, 0, len(sig) - 1)
        rows = sig.iloc[sig_idx]

        matched_delta = rows["signed_mass_delta"].to_numpy(dtype=float)
        error = np.abs(candidate_deltas - matched_delta)
        mass_score = np.clip(
            1.0 - error / max(tolerance, 1e-9),
            0.0,
            1.0,
        )
        mass_score[~np.isfinite(candidate_deltas)] = 0.0

        direction_score = np.where(
            np.sign(candidate_deltas) == np.sign(matched_delta),
            1.0,
            0.0,
        )
        direction_score[
            (np.abs(candidate_deltas) < 1e-12)
            & (np.abs(matched_delta) < 1e-12)
        ] = 1.0

        src_class = rows["source_class"].fillna("").astype(str).to_numpy(dtype=object)
        tgt_class = rows["target_class"].fillna("").astype(str).to_numpy(dtype=object)
        src_super = rows["source_superclass"].fillna("").astype(str).to_numpy(dtype=object)
        tgt_super = rows["target_superclass"].fillna("").astype(str).to_numpy(dtype=object)
        src_types = rows["source_types"].fillna("").astype(str).to_numpy(dtype=object)
        tgt_types = rows["target_types"].fillna("").astype(str).to_numpy(dtype=object)

        transition = np.full(n, CHEMICAL_UNKNOWN, dtype=float)
        transition_available = np.zeros(n, dtype=float)
        state = np.asarray(["unknown"] * n, dtype=object)

        for i in range(n):
            sig_src_types = _types_token_set(src_types[i])
            sig_tgt_types = _types_token_set(tgt_types[i])

            source_has = bool(
                src_class[i] or src_super[i] or sig_src_types
            )
            target_has = bool(
                tgt_class[i] or tgt_super[i] or sig_tgt_types
            )
            seed_has = bool(seed_class or seed_super or seed_types)
            cand_has = bool(
                candidate_class[i] or candidate_super[i] or candidate_types[i]
            )

            if not (source_has and target_has and seed_has and cand_has):
                transition[i] = CHEMICAL_UNKNOWN
                transition_available[i] = 0.5
                state[i] = "unknown"
                continue

            transition_available[i] = 1.0

            # Strongest: exact class transition on both reaction sides.
            if (
                seed_class and candidate_class[i]
                and src_class[i] and tgt_class[i]
                and seed_class == src_class[i]
                and candidate_class[i] == tgt_class[i]
            ):
                transition[i] = CHEMICAL_COMPATIBLE
                state[i] = "compatible"
                continue

            # Broad superclass transition.
            if (
                seed_super and candidate_super[i]
                and src_super[i] and tgt_super[i]
                and seed_super == src_super[i]
                and candidate_super[i] == tgt_super[i]
            ):
                transition[i] = 0.85
                state[i] = "compatible"
                continue

            # PlantCyc TYPES transition. Heterogeneous ontology levels make this
            # positive but less decisive than exact class/superclass agreement.
            source_overlap = bool(seed_types & sig_src_types)
            target_overlap = bool(candidate_types[i] & sig_tgt_types)
            if source_overlap and target_overlap:
                transition[i] = CHEMICAL_PARTIAL
                state[i] = "partial"
                continue

            transition[i] = CHEMICAL_INCOMPATIBLE
            state[i] = "incompatible"

        context_score = np.asarray(
            [
                _reaction_context_quality(r, rid, enz, ec)
                for r, rid, enz, ec in zip(
                    rows["reaction"].fillna("").astype(str),
                    rows["reaction_id"].fillna("").astype(str),
                    rows["enzyme"].fillna("").astype(str),
                    rows["ec_numbers"].fillna("").astype(str),
                )
            ],
            dtype=float,
        )

        reaction_score = (
            mass_score
            * direction_score
            * transition
            * context_score
        )

        # Reaction evidence is available only if there is at least a plausible
        # directed mass signature. Unknown chemistry gives partial availability;
        # explicit incompatibility remains available negative evidence.
        reaction_available = (
            (mass_score > 0)
            * (direction_score > 0)
            * transition_available
        ).astype(float)

        # Select by reaction score, breaking ties toward more available evidence.
        improved = (
            (reaction_score > best_score)
            | (
                np.isclose(reaction_score, best_score)
                & (reaction_available > best_availability)
            )
        )

        best_score[improved] = reaction_score[improved]
        best_mass[improved] = mass_score[improved]
        best_direction[improved] = direction_score[improved]
        best_transition[improved] = transition[improved]
        best_context[improved] = context_score[improved]
        best_availability[improved] = reaction_available[improved]
        best_state[improved] = state[improved]

        reaction_arr = rows["reaction"].fillna("").astype(str).to_numpy(dtype=object)
        enzyme_arr = rows["enzyme"].fillna("").astype(str).to_numpy(dtype=object)
        ec_arr = rows["ec_numbers"].fillna("").astype(str).to_numpy(dtype=object)
        best_reaction[improved] = reaction_arr[improved]
        best_enzyme[improved] = enzyme_arr[improved]
        best_ec[improved] = ec_arr[improved]

    # If no mass-compatible directed reaction exists, reaction evidence is
    # unavailable, not negative.
    no_reaction = best_availability <= 0
    best_score[no_reaction] = 0.0
    best_context[no_reaction] = 0.0
    best_reaction[no_reaction] = ""
    best_enzyme[no_reaction] = ""
    best_ec[no_reaction] = ""

    return (
        best_score,
        best_mass,
        best_direction,
        best_transition,
        best_context,
        best_availability,
        best_state.tolist(),
        best_reaction.tolist(),
        best_enzyme.tolist(),
        best_ec.tolist(),
    )


def pathway_leave_one_out_benchmark_v2d(
    chemistry: pd.DataFrame,
    fingerprints: list[Any],
    resolved_edges: pd.DataFrame,
    pathway_name: str,
    max_trials: int,
    random_seed: int = 42,
    plantcyc_reference: pd.DataFrame | None = None,
    weights: dict[str, float] | None = None,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """
    Engine v2d — hierarchical/ternary evidence with adaptive weighting.

    Missing evidence does not consume score weight. Explicit incompatibility
    remains negative evidence.
    """
    weights = weights or ENGINE_V2D_WEIGHTS

    enriched = enrich_benchmark_chemistry_v2c(
        chemistry,
        resolved_edges,
        plantcyc_reference,
    )

    trials = build_benchmark_trials(
        resolved_edges=resolved_edges,
        chemistry=enriched,
        pathway_name=pathway_name,
        plantcyc_reference=plantcyc_reference,
    )
    if not trials:
        raise ValueError("No eligible PlantCyc pathways for Engine v2d benchmark.")

    rng = np.random.default_rng(random_seed)
    if max_trials < len(trials):
        selected_indices = rng.choice(len(trials), size=max_trials, replace=False)
        trials = [trials[int(i)] for i in selected_indices]

    id_to_pos = {
        str(record_id): pos
        for pos, record_id in enumerate(enriched["record_id"].astype(str))
    }
    n_candidates = len(enriched)
    rows: list[dict[str, Any]] = []

    for trial_number, trial in enumerate(trials, start=1):
        hidden_id = str(trial["hidden_id"])
        hidden_pos = int(trial["hidden_pos"])
        pathway_nodes = list(trial["pathway_node_ids"])
        visible_ids = [x for x in pathway_nodes if x != hidden_id]
        visible_positions = [id_to_pos[x] for x in visible_ids if x in id_to_pos]
        if len(visible_positions) < 2:
            continue

        signatures = build_reaction_signature_table(
            enriched,
            resolved_edges,
            excluded_atlas_id=hidden_id,
        )

        best_total = np.full(n_candidates, -np.inf, dtype=float)
        best_structure = np.zeros(n_candidates, dtype=float)
        best_class = np.zeros(n_candidates, dtype=float)
        best_class_avail = np.zeros(n_candidates, dtype=float)
        best_reaction = np.zeros(n_candidates, dtype=float)
        best_reaction_avail = np.zeros(n_candidates, dtype=float)
        best_mass = np.zeros(n_candidates, dtype=float)
        best_direction = np.zeros(n_candidates, dtype=float)
        best_transition = np.full(n_candidates, CHEMICAL_UNKNOWN, dtype=float)
        best_context = np.zeros(n_candidates, dtype=float)
        best_seed_positions = np.full(n_candidates, -1, dtype=int)
        best_class_state = np.asarray(["unknown"] * n_candidates, dtype=object)
        best_transition_state = np.asarray(["unknown"] * n_candidates, dtype=object)
        best_reaction_name = np.asarray([""] * n_candidates, dtype=object)
        best_enzyme = np.asarray([""] * n_candidates, dtype=object)
        best_ec = np.asarray([""] * n_candidates, dtype=object)

        for seed_pos in visible_positions:
            seed_row = enriched.iloc[seed_pos]

            similarities = np.asarray(
                DataStructs.BulkTanimotoSimilarity(
                    fingerprints[seed_pos], fingerprints
                ),
                dtype=float,
            )

            (
                class_scores,
                class_availability,
                class_states,
            ) = hierarchical_chemical_context_vector_v2d(
                enriched,
                seed_row,
            )

            (
                reaction_scores,
                mass_scores,
                direction_scores,
                transition_scores,
                context_scores,
                reaction_availability,
                transition_states,
                reaction_names,
                enzyme_names,
                ec_numbers,
            ) = reaction_aware_ternary_vector_v2d(
                enriched,
                seed_row,
                signatures,
                tolerance=REACTION_AWARE_MASS_TOLERANCE,
            )

            # Adaptive evidence weighting:
            # structural evidence is always available;
            # class/reaction weights enter only in proportion to availability.
            numerator = (
                weights["structure"] * similarities
                + weights["class_context"] * class_availability * class_scores
                + weights["reaction_context"] * reaction_availability * reaction_scores
            )
            denominator = (
                weights["structure"]
                + weights["class_context"] * class_availability
                + weights["reaction_context"] * reaction_availability
            )
            total = numerator / np.maximum(denominator, 1e-12)

            improved = total > best_total
            best_total[improved] = total[improved]
            best_structure[improved] = similarities[improved]
            best_class[improved] = class_scores[improved]
            best_class_avail[improved] = class_availability[improved]
            best_reaction[improved] = reaction_scores[improved]
            best_reaction_avail[improved] = reaction_availability[improved]
            best_mass[improved] = mass_scores[improved]
            best_direction[improved] = direction_scores[improved]
            best_transition[improved] = transition_scores[improved]
            best_context[improved] = context_scores[improved]
            best_seed_positions[improved] = seed_pos

            class_state_arr = np.asarray(class_states, dtype=object)
            transition_state_arr = np.asarray(transition_states, dtype=object)
            best_class_state[improved] = class_state_arr[improved]
            best_transition_state[improved] = transition_state_arr[improved]

            reaction_arr = np.asarray(reaction_names, dtype=object)
            enzyme_arr = np.asarray(enzyme_names, dtype=object)
            ec_arr = np.asarray(ec_numbers, dtype=object)
            best_reaction_name[improved] = reaction_arr[improved]
            best_enzyme[improved] = enzyme_arr[improved]
            best_ec[improved] = ec_arr[improved]

        best_total[np.asarray(visible_positions, dtype=int)] = -np.inf

        order = np.argsort(best_total)[::-1]
        rank_array = np.where(order == hidden_pos)[0]
        rank = int(rank_array[0]) + 1 if len(rank_array) else n_candidates

        seed_pos = int(best_seed_positions[hidden_pos])
        nearest_row = enriched.iloc[seed_pos] if seed_pos >= 0 else None
        hidden_row = enriched.iloc[hidden_pos]
        effective_universe = n_candidates - len(visible_positions)

        rows.append(
            {
                "trial": trial_number,
                "true_pathway": trial["true_pathway"],
                "true_pathway_id": trial["true_pathway_id"],
                "hidden_id": hidden_id,
                "hidden_plantcyc_id": trial.get("hidden_plantcyc_id", ""),
                "hidden_name": trial["hidden_name"],
                "hidden_types": str(hidden_row.get("types", "")),
                "hidden_class": str(hidden_row.get("class", "")),
                "hidden_superclass": str(hidden_row.get("superclass", "")),
                "hidden_classification_source": str(
                    hidden_row.get("classification_source", "")
                ),
                "nearest_visible_id_v2d": (
                    str(nearest_row.get("record_id", ""))
                    if nearest_row is not None else ""
                ),
                "nearest_visible_name_v2d": (
                    str(nearest_row.get("name", ""))
                    if nearest_row is not None else ""
                ),
                "v2d_score": float(best_total[hidden_pos]),
                "v2d_structure_score": float(best_structure[hidden_pos]),
                "v2d_class_score": float(best_class[hidden_pos]),
                "v2d_class_availability": float(best_class_avail[hidden_pos]),
                "v2d_class_state": str(best_class_state[hidden_pos]),
                "v2d_reaction_score": float(best_reaction[hidden_pos]),
                "v2d_reaction_availability": float(
                    best_reaction_avail[hidden_pos]
                ),
                "v2d_mass_score": float(best_mass[hidden_pos]),
                "v2d_direction_score": float(best_direction[hidden_pos]),
                "v2d_chemical_transition_score": float(
                    best_transition[hidden_pos]
                ),
                "v2d_chemical_transition_state": str(
                    best_transition_state[hidden_pos]
                ),
                "v2d_reaction_context_score": float(
                    best_context[hidden_pos]
                ),
                "v2d_reaction_match": str(best_reaction_name[hidden_pos]),
                "v2d_enzyme_match": str(best_enzyme[hidden_pos]),
                "v2d_ec_match": str(best_ec[hidden_pos]),
                "rank_v2d": rank,
                "reciprocal_rank_v2d": 1.0 / rank if rank > 0 else 0.0,
                "recall_at_5_v2d": int(rank <= 5),
                "recall_at_10_v2d": int(rank <= 10),
                "recall_at_20_v2d": int(rank <= 20),
                "rank_percentile_v2d": 1.0
                - ((rank - 1) / max(effective_universe - 1, 1)),
                "candidate_universe": effective_universe,
                "visible_pathway_compounds": len(visible_positions),
            }
        )

    results = pd.DataFrame(rows)
    if results.empty:
        raise ValueError("No Engine v2d benchmark trials could be completed.")

    summary = {
        "trials": float(len(results)),
        "pathways_tested": float(results["true_pathway"].nunique()),
        "recall_at_5": float(results["recall_at_5_v2d"].mean()),
        "recall_at_10": float(results["recall_at_10_v2d"].mean()),
        "recall_at_20": float(results["recall_at_20_v2d"].mean()),
        "mrr": float(results["reciprocal_rank_v2d"].mean()),
        "median_rank": float(results["rank_v2d"].median()),
        "mean_rank": float(results["rank_v2d"].mean()),
        "median_score": float(results["v2d_score"].median()),
        "median_class": float(results["v2d_class_score"].median()),
        "median_class_availability": float(
            results["v2d_class_availability"].median()
        ),
        "median_reaction": float(results["v2d_reaction_score"].median()),
        "median_reaction_availability": float(
            results["v2d_reaction_availability"].median()
        ),
        "median_transition": float(
            results["v2d_chemical_transition_score"].median()
        ),
        "classified_hidden_fraction": float(
            results["hidden_class"]
            .fillna("").astype(str).str.strip().ne("").mean()
        ),
        "superclass_hidden_fraction": float(
            results["hidden_superclass"]
            .fillna("").astype(str).str.strip().ne("").mean()
        ),
        "types_hidden_fraction": float(
            results["hidden_types"]
            .fillna("").astype(str).str.strip().ne("").mean()
        ),
        "compatible_transition_fraction": float(
            results["v2d_chemical_transition_state"]
            .eq("compatible").mean()
        ),
        "partial_transition_fraction": float(
            results["v2d_chemical_transition_state"]
            .eq("partial").mean()
        ),
        "unknown_transition_fraction": float(
            results["v2d_chemical_transition_state"]
            .eq("unknown").mean()
        ),
        "incompatible_transition_fraction": float(
            results["v2d_chemical_transition_state"]
            .eq("incompatible").mean()
        ),
    }
    return results, summary


def pathway_leave_one_out_benchmark_v2b(
    chemistry: pd.DataFrame,
    fingerprints: list[Any],
    resolved_edges: pd.DataFrame,
    pathway_name: str,
    max_trials: int,
    random_seed: int = 42,
    plantcyc_reference: pd.DataFrame | None = None,
    weights: dict[str, float] | None = None,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """
    Engine v2b: structure + direct PlantCyc classification + reaction-aware evidence.

    Critical benchmark safeguard:
    all curated edges touching the hidden metabolite are removed before
    reaction signatures are built, preventing direct answer leakage.
    """
    weights = weights or ENGINE_V2B_WEIGHTS

    enriched = enrich_benchmark_chemistry_from_plantcyc(
        chemistry,
        resolved_edges,
        plantcyc_reference,
    )

    trials = build_benchmark_trials(
        resolved_edges=resolved_edges,
        chemistry=enriched,
        pathway_name=pathway_name,
        plantcyc_reference=plantcyc_reference,
    )
    if not trials:
        raise ValueError("No eligible PlantCyc pathways for Engine v2b benchmark.")

    rng = np.random.default_rng(random_seed)
    if max_trials < len(trials):
        selected_indices = rng.choice(len(trials), size=max_trials, replace=False)
        trials = [trials[int(i)] for i in selected_indices]

    id_to_pos = {
        str(record_id): pos
        for pos, record_id in enumerate(enriched["record_id"].astype(str))
    }
    n_candidates = len(enriched)
    rows: list[dict[str, Any]] = []

    for trial_number, trial in enumerate(trials, start=1):
        hidden_id = str(trial["hidden_id"])
        hidden_pos = int(trial["hidden_pos"])
        pathway_nodes = list(trial["pathway_node_ids"])

        visible_ids = [x for x in pathway_nodes if x != hidden_id]
        visible_positions = [id_to_pos[x] for x in visible_ids if x in id_to_pos]
        if len(visible_positions) < 2:
            continue

        signatures = build_reaction_signature_table(
            enriched,
            resolved_edges,
            excluded_atlas_id=hidden_id,
        )

        best_total = np.full(n_candidates, -np.inf, dtype=float)
        best_structure = np.zeros(n_candidates, dtype=float)
        best_class = np.zeros(n_candidates, dtype=float)
        best_reaction = np.zeros(n_candidates, dtype=float)
        best_transition = np.zeros(n_candidates, dtype=float)
        best_seed_positions = np.full(n_candidates, -1, dtype=int)
        best_reaction_name = np.asarray([""] * n_candidates, dtype=object)
        best_enzyme = np.asarray([""] * n_candidates, dtype=object)
        best_ec = np.asarray([""] * n_candidates, dtype=object)

        for seed_pos in visible_positions:
            similarities = np.asarray(
                DataStructs.BulkTanimotoSimilarity(
                    fingerprints[seed_pos], fingerprints
                ),
                dtype=float,
            )
            class_scores = class_context_vector(enriched, enriched.iloc[seed_pos])
            (
                reaction_scores,
                transition_scores,
                reaction_names,
                enzyme_names,
                ec_numbers,
            ) = reaction_aware_context_vector(
                enriched,
                enriched.iloc[seed_pos],
                signatures,
                tolerance=REACTION_AWARE_MASS_TOLERANCE,
            )

            total = (
                weights["structure"] * similarities
                + weights["class_context"] * class_scores
                + weights["reaction_context"] * reaction_scores
            )

            improved = total > best_total
            best_total[improved] = total[improved]
            best_structure[improved] = similarities[improved]
            best_class[improved] = class_scores[improved]
            best_reaction[improved] = reaction_scores[improved]
            best_transition[improved] = transition_scores[improved]
            best_seed_positions[improved] = seed_pos

            reaction_arr = np.asarray(reaction_names, dtype=object)
            enzyme_arr = np.asarray(enzyme_names, dtype=object)
            ec_arr = np.asarray(ec_numbers, dtype=object)
            best_reaction_name[improved] = reaction_arr[improved]
            best_enzyme[improved] = enzyme_arr[improved]
            best_ec[improved] = ec_arr[improved]

        best_total[np.asarray(visible_positions, dtype=int)] = -np.inf

        order = np.argsort(best_total)[::-1]
        rank_array = np.where(order == hidden_pos)[0]
        rank = int(rank_array[0]) + 1 if len(rank_array) else n_candidates

        seed_pos = int(best_seed_positions[hidden_pos])
        nearest_row = enriched.iloc[seed_pos] if seed_pos >= 0 else None
        effective_universe = n_candidates - len(visible_positions)

        rows.append(
            {
                "trial": trial_number,
                "true_pathway": trial["true_pathway"],
                "true_pathway_id": trial["true_pathway_id"],
                "hidden_id": hidden_id,
                "hidden_plantcyc_id": trial.get("hidden_plantcyc_id", ""),
                "hidden_name": trial["hidden_name"],
                "hidden_types": str(enriched.iloc[hidden_pos].get("types", "")),
                "hidden_class": str(enriched.iloc[hidden_pos].get("class", "")),
                "hidden_superclass": str(enriched.iloc[hidden_pos].get("superclass", "")),
                "hidden_classification_source": str(
                    enriched.iloc[hidden_pos].get("classification_source", "")
                ),
                "nearest_visible_id_v2b": (
                    str(nearest_row.get("record_id", "")) if nearest_row is not None else ""
                ),
                "nearest_visible_name_v2b": (
                    str(nearest_row.get("name", "")) if nearest_row is not None else ""
                ),
                "v2b_score": float(best_total[hidden_pos]),
                "v2b_structure_score": float(best_structure[hidden_pos]),
                "v2b_class_score": float(best_class[hidden_pos]),
                "v2b_reaction_score": float(best_reaction[hidden_pos]),
                "v2b_class_transition_score": float(best_transition[hidden_pos]),
                "v2b_reaction_match": str(best_reaction_name[hidden_pos]),
                "v2b_enzyme_match": str(best_enzyme[hidden_pos]),
                "v2b_ec_match": str(best_ec[hidden_pos]),
                "rank_v2b": rank,
                "reciprocal_rank_v2b": 1.0 / rank if rank > 0 else 0.0,
                "recall_at_5_v2b": int(rank <= 5),
                "recall_at_10_v2b": int(rank <= 10),
                "recall_at_20_v2b": int(rank <= 20),
                "rank_percentile_v2b": 1.0
                - ((rank - 1) / max(effective_universe - 1, 1)),
                "candidate_universe": effective_universe,
                "visible_pathway_compounds": len(visible_positions),
                "reaction_signatures_available": len(signatures),
            }
        )

    results = pd.DataFrame(rows)
    if results.empty:
        raise ValueError("No Engine v2b benchmark trials could be completed.")

    summary = {
        "trials": float(len(results)),
        "pathways_tested": float(results["true_pathway"].nunique()),
        "recall_at_5": float(results["recall_at_5_v2b"].mean()),
        "recall_at_10": float(results["recall_at_10_v2b"].mean()),
        "recall_at_20": float(results["recall_at_20_v2b"].mean()),
        "mrr": float(results["reciprocal_rank_v2b"].mean()),
        "median_rank": float(results["rank_v2b"].median()),
        "mean_rank": float(results["rank_v2b"].mean()),
        "median_score": float(results["v2b_score"].median()),
        "median_structure": float(results["v2b_structure_score"].median()),
        "median_class": float(results["v2b_class_score"].median()),
        "median_reaction": float(results["v2b_reaction_score"].median()),
        "median_class_transition": float(
            results["v2b_class_transition_score"].median()
        ),
        "classified_hidden_fraction": float(
            results["hidden_class"].fillna("").astype(str).str.strip().ne("").mean()
        ),
        "superclass_hidden_fraction": float(
            results["hidden_superclass"].fillna("").astype(str).str.strip().ne("").mean()
        ),
    }
    return results, summary


def pathway_leave_one_out_benchmark_v2a(
    chemistry: pd.DataFrame,
    fingerprints: list[Any],
    resolved_edges: pd.DataFrame,
    pathway_name: str,
    max_trials: int,
    random_seed: int = 42,
    plantcyc_reference: pd.DataFrame | None = None,
    weights: dict[str, float] | None = None,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """
    Engine v2a benchmark.

    Ranking uses only non-topological evidence so the gold-standard pathway
    itself is not leaked into candidate scoring:
      - Morgan/Tanimoto structural similarity
      - class/superclass compatibility
      - compatibility with common biosynthetic mass transformations

    The visible metabolites are still restricted to the true PlantCyc pathway,
    exactly as in the v1 benchmark.
    """
    weights = weights or ENGINE_V2A_WEIGHTS
    trials = build_benchmark_trials(
        resolved_edges=resolved_edges,
        chemistry=chemistry,
        pathway_name=pathway_name,
        plantcyc_reference=plantcyc_reference,
    )
    if not trials:
        raise ValueError("No eligible PlantCyc pathways for Engine v2a benchmark.")

    rng = np.random.default_rng(random_seed)
    if max_trials < len(trials):
        selected_indices = rng.choice(len(trials), size=max_trials, replace=False)
        trials = [trials[int(i)] for i in selected_indices]

    id_to_pos = {
        str(record_id): pos
        for pos, record_id in enumerate(chemistry["record_id"].astype(str))
    }
    masses = pd.to_numeric(
        chemistry.get("exact_mass", pd.Series(np.nan, index=chemistry.index)),
        errors="coerce",
    ).to_numpy(dtype=float)
    n_candidates = len(chemistry)
    rows: list[dict[str, Any]] = []

    for trial_number, trial in enumerate(trials, start=1):
        hidden_id = str(trial["hidden_id"])
        hidden_pos = int(trial["hidden_pos"])
        pathway_nodes = list(trial["pathway_node_ids"])
        visible_ids = [x for x in pathway_nodes if x != hidden_id]
        visible_positions = [id_to_pos[x] for x in visible_ids if x in id_to_pos]
        if len(visible_positions) < 2:
            continue

        best_total = np.full(n_candidates, -np.inf, dtype=float)
        best_structure = np.zeros(n_candidates, dtype=float)
        best_class = np.zeros(n_candidates, dtype=float)
        best_transform = np.zeros(n_candidates, dtype=float)
        best_seed_positions = np.full(n_candidates, -1, dtype=int)

        for seed_pos in visible_positions:
            similarities = np.asarray(
                DataStructs.BulkTanimotoSimilarity(
                    fingerprints[seed_pos], fingerprints
                ),
                dtype=float,
            )
            class_scores = class_context_vector(chemistry, chemistry.iloc[seed_pos])
            transform_scores = transformation_context_vector(
                masses,
                safe_float(chemistry.iloc[seed_pos].get("exact_mass", np.nan), np.nan),
                tolerance=0.040,
            )
            total = (
                weights["structure"] * similarities
                + weights["class_context"] * class_scores
                + weights["transformation"] * transform_scores
            )
            improved = total > best_total
            best_total[improved] = total[improved]
            best_structure[improved] = similarities[improved]
            best_class[improved] = class_scores[improved]
            best_transform[improved] = transform_scores[improved]
            best_seed_positions[improved] = seed_pos

        best_total[np.asarray(visible_positions, dtype=int)] = -np.inf
        order = np.argsort(best_total)[::-1]
        rank_array = np.where(order == hidden_pos)[0]
        rank = int(rank_array[0]) + 1 if len(rank_array) else n_candidates

        seed_pos = int(best_seed_positions[hidden_pos])
        nearest_row = chemistry.iloc[seed_pos] if seed_pos >= 0 else None
        hidden_row = chemistry.iloc[hidden_pos]
        relationship, delta = ("", np.nan)
        if nearest_row is not None:
            relationship, delta = infer_transformation(
                safe_float(nearest_row.get("exact_mass", 0.0)),
                safe_float(hidden_row.get("exact_mass", 0.0)),
                tolerance=0.040,
            )

        effective_universe = n_candidates - len(visible_positions)
        rows.append(
            {
                "trial": trial_number,
                "true_pathway": trial["true_pathway"],
                "true_pathway_id": trial["true_pathway_id"],
                "hidden_id": hidden_id,
                "hidden_plantcyc_id": trial.get("hidden_plantcyc_id", ""),
                "hidden_name": trial["hidden_name"],
                "hidden_class": trial["hidden_class"],
                "hidden_superclass": trial["hidden_superclass"],
                "hidden_types": trial.get("hidden_types", ""),
                "hidden_classification_source": trial.get("hidden_classification_source", ""),
                "nearest_visible_id_v2a": (
                    str(chemistry.iloc[seed_pos]["record_id"]) if seed_pos >= 0 else ""
                ),
                "nearest_visible_name_v2a": (
                    str(nearest_row.get("name", "")) if nearest_row is not None else ""
                ),
                "v2a_score": float(best_total[hidden_pos]),
                "v2a_structure_score": float(best_structure[hidden_pos]),
                "v2a_class_score": float(best_class[hidden_pos]),
                "v2a_transformation_score": float(best_transform[hidden_pos]),
                "v2a_predicted_relationship": relationship,
                "v2a_mass_delta": delta,
                "rank_v2a": rank,
                "reciprocal_rank_v2a": 1.0 / rank if rank > 0 else 0.0,
                "recall_at_5_v2a": int(rank <= 5),
                "recall_at_10_v2a": int(rank <= 10),
                "recall_at_20_v2a": int(rank <= 20),
                "rank_percentile_v2a": 1.0
                - ((rank - 1) / max(effective_universe - 1, 1)),
                "candidate_universe": effective_universe,
                "visible_pathway_compounds": len(visible_positions),
            }
        )

    results = pd.DataFrame(rows)
    if results.empty:
        raise ValueError("No Engine v2a benchmark trials could be completed.")

    summary = {
        "trials": float(len(results)),
        "pathways_tested": float(results["true_pathway"].nunique()),
        "recall_at_5": float(results["recall_at_5_v2a"].mean()),
        "recall_at_10": float(results["recall_at_10_v2a"].mean()),
        "recall_at_20": float(results["recall_at_20_v2a"].mean()),
        "mrr": float(results["reciprocal_rank_v2a"].mean()),
        "median_rank": float(results["rank_v2a"].median()),
        "mean_rank": float(results["rank_v2a"].mean()),
        "median_score": float(results["v2a_score"].median()),
        "median_structure": float(results["v2a_structure_score"].median()),
        "median_class": float(results["v2a_class_score"].median()),
        "median_transformation": float(results["v2a_transformation_score"].median()),
    }
    return results, summary


def _compatibility_between_rows(a: pd.Series, b: pd.Series) -> float:
    a_class = str(a.get("class", "")).strip().casefold()
    b_class = str(b.get("class", "")).strip().casefold()
    if a_class and b_class and a_class == b_class:
        return 1.0
    a_super = str(a.get("superclass", "")).strip().casefold()
    b_super = str(b.get("superclass", "")).strip().casefold()
    if a_super and b_super and a_super == b_super:
        return 0.70
    return 0.0




def canonical_parent_smiles_for_identity(value: Any) -> str:
    """
    Canonical, charge-normalized SMILES used only for identity reconciliation.

    This helps reconcile acid/base representations such as caffeic acid vs
    trans-caffeate without changing the stored structure or benchmark logic.
    """
    raw = str(value or "").strip()
    if not raw or is_generic_or_unsupported_smiles(raw):
        return ""
    try:
        mol = Chem.MolFromSmiles(raw)
        if mol is None:
            return ""
        try:
            from rdkit.Chem.MolStandardize import rdMolStandardize
            mol = rdMolStandardize.Uncharger().uncharge(mol)
        except Exception:
            pass
        return Chem.MolToSmiles(mol, canonical=True)
    except Exception:
        return ""




def stereochemistry_difference_type(smiles_a: Any, smiles_b: Any) -> str:
    """
    Classify what stereochemical information differs between two structures.

    Diagnostic only. It does NOT affect identity reconciliation, scores, or
    experimental status.

    Returns one of:
      - "unspecified_tetrahedral_stereochemistry"
      - "unspecified_double_bond_geometry"
      - "tetrahedral_and_double_bond_stereochemistry"
      - "stereochemistry_difference_unspecified"
      - ""
    """
    raw_a = str(smiles_a or "").strip()
    raw_b = str(smiles_b or "").strip()
    if not raw_a or not raw_b:
        return ""

    try:
        mol_a = Chem.MolFromSmiles(raw_a)
        mol_b = Chem.MolFromSmiles(raw_b)
        if mol_a is None or mol_b is None:
            return ""

        try:
            from rdkit.Chem.MolStandardize import rdMolStandardize
            mol_a = rdMolStandardize.Uncharger().uncharge(mol_a)
            mol_b = rdMolStandardize.Uncharger().uncharge(mol_b)
        except Exception:
            pass

        # Must represent the same constitutional structure after removing stereo.
        a_no = Chem.Mol(mol_a)
        b_no = Chem.Mol(mol_b)
        Chem.RemoveStereochemistry(a_no)
        Chem.RemoveStereochemistry(b_no)
        a_parent = Chem.MolToSmiles(a_no, canonical=True, isomericSmiles=False)
        b_parent = Chem.MolToSmiles(b_no, canonical=True, isomericSmiles=False)

        if not a_parent or a_parent != b_parent:
            return ""

        def stereo_profile(mol):
            tetra_defined = 0
            double_defined = 0

            # Tetrahedral stereochemistry.
            for atom in mol.GetAtoms():
                tag = atom.GetChiralTag()
                if tag != Chem.rdchem.ChiralType.CHI_UNSPECIFIED:
                    tetra_defined += 1

            # Double-bond stereochemistry (E/Z or cis/trans encoding).
            for bond in mol.GetBonds():
                if bond.GetBondType() != Chem.rdchem.BondType.DOUBLE:
                    continue
                stereo = bond.GetStereo()
                if stereo not in (
                    Chem.rdchem.BondStereo.STEREONONE,
                    Chem.rdchem.BondStereo.STEREOANY,
                ):
                    double_defined += 1

            return tetra_defined, double_defined

        tetra_a, double_a = stereo_profile(mol_a)
        tetra_b, double_b = stereo_profile(mol_b)

        tetra_diff = tetra_a != tetra_b
        double_diff = double_a != double_b

        if tetra_diff and double_diff:
            return "tetrahedral_and_double_bond_stereochemistry"
        if tetra_diff:
            return "unspecified_tetrahedral_stereochemistry"
        if double_diff:
            return "unspecified_double_bond_geometry"

        # The isomeric forms differ but counts alone did not identify the class.
        iso_a = Chem.MolToSmiles(mol_a, canonical=True, isomericSmiles=True)
        iso_b = Chem.MolToSmiles(mol_b, canonical=True, isomericSmiles=True)
        if iso_a != iso_b:
            return "stereochemistry_difference_unspecified"

        return ""
    except Exception:
        return ""


def stereochemistry_insensitive_parent_smiles(value: Any) -> str:
    """
    Canonical parent structure with stereochemistry removed.

    Used ONLY as a late fallback in experimental identity reconciliation.
    It does not assert stereochemical identity; it only allows an experimental
    annotation such as "naringenin" to reconnect to a stereospecific PlantCyc
    biosynthetic frame such as "(2S)-naringenin".

    Charge is neutralized when possible, then atom/bond stereochemistry is removed.
    """
    raw = str(value or "").strip()
    if not raw or is_generic_or_unsupported_smiles(raw):
        return ""

    try:
        mol = Chem.MolFromSmiles(raw)
        if mol is None:
            return ""

        try:
            from rdkit.Chem.MolStandardize import rdMolStandardize
            mol = rdMolStandardize.Uncharger().uncharge(mol)
        except Exception:
            pass

        # Explicitly remove atom and bond stereochemistry.
        Chem.RemoveStereochemistry(mol)

        return Chem.MolToSmiles(
            mol,
            canonical=True,
            isomericSmiles=False,
        )
    except Exception:
        return ""


def normalize_identity_name(value: Any) -> str:
    """
    Conservative identity-name normalization for PlantCyc frame reconciliation.

    Compared with Study Annotation matching, this additionally removes leading
    stereochemical locants such as '(2S)-' only for fallback identity matching.
    """
    raw = normalize_chemical_name_for_matching(value)
    raw = re.sub(
        r"^\s*(?:\d*[rs](?:\s+\d*[rs])*)\s+",
        "",
        raw,
        flags=re.IGNORECASE,
    )
    return re.sub(r"\s+", " ", raw).strip()


def build_experimental_identity_reconciliation(
    chemistry: pd.DataFrame,
    resolved_edges: pd.DataFrame,
    detected_ids: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Reconcile detected experimental records with PlantCyc/Atlas frames used by
    curated edges.

    Priority:
      1. exact full InChIKey
      2. canonical SMILES
      3. charge-normalized canonical parent SMILES
      4. unique normalized primary name / synonym alias

    Only edge-node identities that map uniquely to one detected compound are
    collapsed. Ambiguous identity mappings are left untouched.

    Returns:
      reconciled_edges
      reconciliation_table
    """
    if resolved_edges is None or resolved_edges.empty:
        return pd.DataFrame(), pd.DataFrame()

    id_to_pos = {
        str(rid): int(pos)
        for pos, rid in enumerate(
            chemistry["record_id"].fillna("").astype(str)
        )
        if str(rid).strip()
    }

    detected_ids = [
        str(x)
        for x in detected_ids
        if str(x) in id_to_pos
    ]
    detected_set = set(detected_ids)

    # Only frames that actually participate in curated edges need reconciliation.
    edge_ids = set(
        resolved_edges["atlas_source_id"]
        .fillna("")
        .astype(str)
        .str.strip()
    )
    edge_ids.update(
        resolved_edges["atlas_target_id"]
        .fillna("")
        .astype(str)
        .str.strip()
    )
    edge_ids.discard("")

    alias_columns = [
        col
        for col in chemistry.columns
        if str(col).casefold() in {
            "synonym",
            "synonyms",
            "common_name",
            "common_names",
            "systematic_name",
            "alternative_name",
            "alternative_names",
            "aliases",
            "names",
            "common_name_raw",
        }
        or "synonym" in str(col).casefold()
    ]

    def identity_tokens(record_id: str) -> dict[str, set[str]]:
        pos = id_to_pos.get(str(record_id))
        if pos is None:
            return {
                "inchikey": set(),
                "canonical_smiles": set(),
                "parent_smiles": set(),
                "stereo_insensitive_smiles": set(),
                "name": set(),
            }

        row = chemistry.iloc[pos]
        tokens = {
            "inchikey": set(),
            "canonical_smiles": set(),
            "parent_smiles": set(),
            "stereo_insensitive_smiles": set(),
            "name": set(),
        }

        ikey = str(row.get("inchikey", "")).strip().upper()
        if ikey and ikey != "NAN":
            tokens["inchikey"].add(ikey)

        smiles = str(row.get("smiles", "")).strip()
        canonical = canonicalize_smiles_value(smiles)
        if canonical:
            tokens["canonical_smiles"].add(canonical)
        parent = canonical_parent_smiles_for_identity(smiles)
        if parent:
            tokens["parent_smiles"].add(parent)

        stereo_parent = stereochemistry_insensitive_parent_smiles(smiles)
        if stereo_parent:
            tokens["stereo_insensitive_smiles"].add(stereo_parent)

        primary = normalize_identity_name(row.get("name", ""))
        if primary:
            tokens["name"].add(primary)

        for col in alias_columns:
            raw_aliases = str(row.get(col, "") or "").strip()
            if not raw_aliases or raw_aliases.casefold() == "nan":
                continue
            for alias in re.split(r"[|;]", raw_aliases):
                key = normalize_identity_name(alias)
                if key:
                    tokens["name"].add(key)

        return tokens

    detected_tokens = {
        rid: identity_tokens(rid)
        for rid in detected_ids
    }

    # Build inverted indices for unique detected identities.
    indices: dict[str, dict[str, set[str]]] = {
        "inchikey": defaultdict(set),
        "canonical_smiles": defaultdict(set),
        "parent_smiles": defaultdict(set),
        "stereo_insensitive_smiles": defaultdict(set),
        "name": defaultdict(set),
    }
    for detected_id, token_groups in detected_tokens.items():
        for kind, values in token_groups.items():
            for token in values:
                indices[kind][token].add(detected_id)

    priority = [
        ("inchikey", "exact_inchikey"),
        ("canonical_smiles", "canonical_smiles"),
        ("parent_smiles", "charge_normalized_smiles"),
        (
            "stereo_insensitive_smiles",
            "stereochemistry_insensitive_structure",
        ),
        ("name", "normalized_name_or_alias"),
    ]

    def _identity_name_is_specific(token: str) -> bool:
        """
        Reject low-information alias tokens in identity reconciliation.

        Greek/stereochemical descriptors such as alpha/beta/gamma, generic
        chemical words, and very short fragments must never be sufficient to
        collapse two database frames.
        """
        key = str(token or "").strip().casefold()
        if not key:
            return False
        words = re.findall(r"[a-z0-9]+", key)
        if not words:
            return False

        generic = {
            "alpha", "beta", "gamma", "delta",
            "cis", "trans", "d", "l", "dl", "rac", "meso",
            "compound", "metabolite", "acid", "base", "form",
            "isomer", "unknown", "natural", "product",
        }
        informative = [w for w in words if w not in generic and len(w) >= 3]
        if not informative:
            return False

        # One chemically specific long token is enough (e.g. naringenin);
        # otherwise require at least two informative tokens.
        return max(map(len, informative)) >= 6 or len(informative) >= 2

    def _structure_tokens_for_identity(token_groups: dict[str, set[str]]) -> set[str]:
        values: set[str] = set()
        for group in (
            "canonical_smiles",
            "parent_smiles",
            "stereo_insensitive_smiles",
        ):
            values.update(token_groups.get(group, set()))
        return values

    frame_to_detected: dict[str, str] = {}
    rows: list[dict[str, Any]] = []

    for frame_id in sorted(edge_ids):
        # No remapping is required when the curated frame already is the detected ID.
        if frame_id in detected_set:
            rows.append(
                {
                    "detected_record_id": frame_id,
                    "curated_frame_id": frame_id,
                    "reconciliation_method": "same_record_id",
                    "identity_token": frame_id,
                    "reconciled": False,
                    "ambiguous": False,
                }
            )
            continue

        frame_tokens = identity_tokens(frame_id)
        selected_detected = ""
        selected_method = ""
        selected_token = ""
        ambiguous = False

        for kind, method in priority:
            hits_for_kind: set[str] = set()
            supporting_tokens: list[str] = []

            for token in frame_tokens[kind]:
                hits = indices[kind].get(token, set())
                if hits:
                    hits_for_kind.update(hits)
                    supporting_tokens.append(token)

            if len(hits_for_kind) == 1:
                candidate_detected = next(iter(hits_for_kind))
                candidate_token = supporting_tokens[0] if supporting_tokens else ""

                if kind == "name":
                    # Name/alias reconciliation is a last-resort bridge, not a
                    # substitute for chemical identity. Require a chemically
                    # informative name. When both records have structures,
                    # also require constitutional/parent-structure compatibility.
                    if not _identity_name_is_specific(candidate_token):
                        continue

                    frame_structure = _structure_tokens_for_identity(frame_tokens)
                    detected_structure = _structure_tokens_for_identity(
                        detected_tokens.get(candidate_detected, {})
                    )
                    if (
                        frame_structure
                        and detected_structure
                        and frame_structure.isdisjoint(detected_structure)
                    ):
                        # Same/related wording but incompatible structures:
                        # never collapse these database frames.
                        continue

                selected_detected = candidate_detected
                selected_method = method
                selected_token = candidate_token
                break

            if len(hits_for_kind) > 1:
                ambiguous = True
                break

        if selected_detected:
            frame_to_detected[frame_id] = selected_detected
            rows.append(
                {
                    "detected_record_id": selected_detected,
                    "curated_frame_id": frame_id,
                    "reconciliation_method": selected_method,
                    "identity_token": selected_token,
                    "reconciled": True,
                    "ambiguous": False,
                }
            )
        elif ambiguous:
            rows.append(
                {
                    "detected_record_id": "",
                    "curated_frame_id": frame_id,
                    "reconciliation_method": "ambiguous_identity",
                    "identity_token": "",
                    "reconciled": False,
                    "ambiguous": True,
                }
            )

    reconciled = resolved_edges.copy()
    reconciled["original_atlas_source_id"] = (
        reconciled["atlas_source_id"].fillna("").astype(str)
    )
    reconciled["original_atlas_target_id"] = (
        reconciled["atlas_target_id"].fillna("").astype(str)
    )

    reconciled["atlas_source_id"] = (
        reconciled["original_atlas_source_id"]
        .map(lambda x: frame_to_detected.get(str(x), str(x)))
    )
    reconciled["atlas_target_id"] = (
        reconciled["original_atlas_target_id"]
        .map(lambda x: frame_to_detected.get(str(x), str(x)))
    )

    # Remove identity-collapse self loops. They are not biochemical reactions.
    reconciled = reconciled.loc[
        reconciled["atlas_source_id"].astype(str)
        .ne(reconciled["atlas_target_id"].astype(str))
    ].reset_index(drop=True)

    reconciliation = pd.DataFrame(rows)
    if not reconciliation.empty:
        reconciliation["stereochemistry_not_established"] = (
            reconciliation["reconciliation_method"]
            .fillna("")
            .astype(str)
            .eq("stereochemistry_insensitive_structure")
        )
        name_lookup = {
            str(rid): str(chemistry.iloc[pos].get("name", "")).strip()
            for rid, pos in id_to_pos.items()
        }
        smiles_lookup = {
            str(rid): str(chemistry.iloc[pos].get("smiles", "")).strip()
            for rid, pos in id_to_pos.items()
        }
        reconciliation["detected_name"] = (
            reconciliation["detected_record_id"]
            .map(name_lookup)
            .fillna("")
        )
        reconciliation["curated_frame_name"] = (
            reconciliation["curated_frame_id"]
            .map(name_lookup)
            .fillna("")
        )

        reconciliation["stereochemistry_difference_type"] = ""
        stereo_mask = reconciliation[
            "reconciliation_method"
        ].fillna("").astype(str).eq(
            "stereochemistry_insensitive_structure"
        )

        if stereo_mask.any():
            reconciliation.loc[
                stereo_mask,
                "stereochemistry_difference_type",
            ] = reconciliation.loc[stereo_mask].apply(
                lambda row: stereochemistry_difference_type(
                    smiles_lookup.get(
                        str(row.get("detected_record_id", "")),
                        "",
                    ),
                    smiles_lookup.get(
                        str(row.get("curated_frame_id", "")),
                        "",
                    ),
                ),
                axis=1,
            )

        interpretation_map = {
            "unspecified_tetrahedral_stereochemistry": (
                "Biosynthetic frame reconciliation required ignoring "
                "tetrahedral stereochemistry. The experimental annotation "
                "does not establish the specific chiral configuration "
                "represented by the PlantCyc frame."
            ),
            "unspecified_double_bond_geometry": (
                "Biosynthetic frame reconciliation required ignoring "
                "double-bond geometry. The experimental annotation does not "
                "establish the specific E/Z geometry represented by the "
                "PlantCyc frame."
            ),
            "tetrahedral_and_double_bond_stereochemistry": (
                "Biosynthetic frame reconciliation required ignoring both "
                "tetrahedral stereochemistry and double-bond geometry. The "
                "experimental annotation does not establish those "
                "stereochemical assignments."
            ),
            "stereochemistry_difference_unspecified": (
                "Biosynthetic frame reconciliation required ignoring "
                "stereochemistry, but the stereochemical difference could "
                "not be classified more specifically."
            ),
            "": (
                "Identity reconciliation does not require removal of "
                "stereochemical information."
            ),
        }

        reconciliation["identity_interpretation"] = (
            reconciliation["stereochemistry_difference_type"]
            .fillna("")
            .map(interpretation_map)
            .fillna(
                "Identity reconciliation does not require removal of "
                "stereochemical information."
            )
        )

    return reconciled, reconciliation


def experimental_module_context(
    candidate_id: str,
    detected_ids: list[str],
    chemistry: pd.DataFrame,
    fingerprints: list[Any],
    resolved_edges: pd.DataFrame,
    id_to_pos: dict[str, int],
    reconciliation_table: pd.DataFrame | None = None,
    max_network_distance: int = 3,
) -> dict[str, Any]:
    """Build an experimental candidate-specific module plus human-readable support evidence."""
    candidate_id = str(candidate_id)
    all_context = [str(x) for x in detected_ids if str(x) != candidate_id]

    empty_result = {
        "module_ids": [], "module_names": [], "module_size": 0,
        "module_context_coherence": 0.0, "module_v31_score": 0.0,
        "module_reaction_score": 0.0, "module_pathway_score": 0.0,
        "module_network_score": 0.0, "module_structural_score": 0.0,
        "module_direct_reaction_coverage": 0.0, "module_pathway_coverage": 0.0,
        "module_mean_network_coverage": 0.0, "module_basis": "",
        "module_support_summary": "", "module_evidence_rows": [],
        "identity_reconciliation_count": 0,
        "identity_reconciled_frames": "",
        "identity_reconciliation_methods": "",
        "stereochemistry_reconciliation_used": False,
        "stereochemistry_difference_type": "",
    }
    if not all_context or resolved_edges is None or resolved_edges.empty:
        return empty_result.copy()

    working = resolved_edges.copy()
    working["atlas_source_id"] = working["atlas_source_id"].fillna("").astype(str)
    working["atlas_target_id"] = working["atlas_target_id"].fillna("").astype(str)
    for col in ["pathway", "pathway_id", "reaction", "reaction_id", "enzyme"]:
        if col not in working.columns:
            working[col] = ""
        working[col] = working[col].fillna("").astype(str)

    memberships: dict[str, set[str]] = defaultdict(set)
    graph = nx.Graph()
    for _, edge in working.iterrows():
        src = str(edge.get("atlas_source_id", "")).strip()
        tgt = str(edge.get("atlas_target_id", "")).strip()
        pathway = str(edge.get("pathway", "")).strip()
        if src and tgt:
            graph.add_edge(src, tgt)
        if pathway:
            if src: memberships[src].add(pathway)
            if tgt: memberships[tgt].add(pathway)

    def compound_name(rid: str) -> str:
        pos = id_to_pos.get(str(rid))
        if pos is None:
            return str(rid)
        return str(chemistry.iloc[pos].get("name", "")).strip() or str(rid)

    def edges_between(a: str, b: str) -> pd.DataFrame:
        return working.loc[
            (working["atlas_source_id"].eq(a) & working["atlas_target_id"].eq(b))
            | (working["atlas_source_id"].eq(b) & working["atlas_target_id"].eq(a))
        ]

    candidate_pathways = memberships.get(candidate_id, set())
    basis: dict[str, set[str]] = defaultdict(set)
    module_ids: set[str] = set()
    distances: dict[str, int] = {}
    if candidate_id in graph:
        try:
            distances = {str(k): int(v) for k, v in nx.single_source_shortest_path_length(
                graph, candidate_id, cutoff=max_network_distance
            ).items()}
        except Exception:
            distances = {}

    for other in all_context:
        if candidate_id in graph and graph.has_edge(candidate_id, other):
            module_ids.add(other); basis[other].add("direct reaction")
        shared = candidate_pathways & memberships.get(other, set())
        if shared:
            module_ids.add(other); basis[other].add("shared pathway")
        distance = distances.get(other)
        if distance is not None and 1 <= distance <= max_network_distance:
            module_ids.add(other); basis[other].add(f"network distance {distance}")

    module_list = sorted(x for x in module_ids if x in id_to_pos)
    if not module_list:
        return empty_result.copy()

    evidence_rows: list[dict[str, Any]] = []
    candidate_name = compound_name(candidate_id)
    for other in module_list:
        direct = edges_between(candidate_id, other)
        shared_pathways = sorted(candidate_pathways & memberships.get(other, set()))
        def unique(col: str, frame: pd.DataFrame = direct) -> list[str]:
            return sorted({str(x).strip() for x in frame.get(col, pd.Series(dtype=str)) if str(x).strip()})

        path_ids, path_names = [], []
        path_reactions, path_pathways = set(), set()
        try:
            path_ids = [str(x) for x in nx.shortest_path(graph, candidate_id, other)]
            path_names = [compound_name(x) for x in path_ids]
            for a, b in zip(path_ids[:-1], path_ids[1:]):
                seg = edges_between(a, b)
                path_reactions.update(unique("reaction", seg))
                path_pathways.update(unique("pathway", seg))
        except Exception:
            pass

        evidence_rows.append({
            "candidate_id": candidate_id,
            "candidate_name": candidate_name,
            "supporting_compound_id": other,
            "supporting_compound_name": compound_name(other),
            "evidence_type": " | ".join(sorted(basis.get(other, set()))),
            "network_distance": distances.get(other, np.nan),
            "shared_pathways": " | ".join(shared_pathways),
            "direct_reactions": " | ".join(unique("reaction")),
            "direct_reaction_ids": " | ".join(unique("reaction_id")),
            "direct_enzymes": " | ".join(unique("enzyme")),
            "direct_edge_pathways": " | ".join(unique("pathway")),
            "shortest_path_ids": " -> ".join(path_ids),
            "shortest_path_names": " -> ".join(path_names),
            "path_reactions": " | ".join(sorted(path_reactions)),
            "path_pathways": " | ".join(sorted(path_pathways)),
        })

    module_score = _v3_candidate_context_score(
        candidate_id=candidate_id, context_ids=module_list, chemistry=chemistry,
        fingerprints=fingerprints, resolved_edges=resolved_edges, id_to_pos=id_to_pos,
    )

    basis_text = "|".join(
        f"{compound_name(cid)} [{cid}]: {', '.join(sorted(basis.get(cid, set())))}"
        for cid in module_list
    )
    summary_parts = []
    for ev in evidence_rows:
        details = [ev["evidence_type"]]
        if ev["shared_pathways"]: details.append(f"pathway={ev['shared_pathways']}")
        if ev["direct_reactions"]: details.append(f"reaction={ev['direct_reactions']}")
        elif ev["path_reactions"]: details.append(f"path reactions={ev['path_reactions']}")
        if ev["shortest_path_names"] and safe_float(ev["network_distance"], 0) > 1:
            details.append(f"via {ev['shortest_path_names']}")
        summary_parts.append(f"{ev['supporting_compound_name']}: " + "; ".join(details))

    candidate_reconciliation = pd.DataFrame()
    if (
        reconciliation_table is not None
        and isinstance(reconciliation_table, pd.DataFrame)
        and not reconciliation_table.empty
        and "detected_record_id" in reconciliation_table.columns
    ):
        candidate_reconciliation = reconciliation_table.loc[
            reconciliation_table["detected_record_id"]
            .fillna("")
            .astype(str)
            .eq(candidate_id)
            & reconciliation_table.get(
                "reconciled",
                pd.Series(False, index=reconciliation_table.index),
            ).astype(bool)
        ].copy()

    reconciled_frames = (
        "|".join(
            sorted(
                candidate_reconciliation["curated_frame_id"]
                .fillna("")
                .astype(str)
                .loc[lambda s: s.ne("")]
                .unique()
            )
        )
        if not candidate_reconciliation.empty
        else ""
    )
    reconciliation_methods = (
        "|".join(
            sorted(
                candidate_reconciliation["reconciliation_method"]
                .fillna("")
                .astype(str)
                .loc[lambda s: s.ne("")]
                .unique()
            )
        )
        if not candidate_reconciliation.empty
        else ""
    )

    stereochemistry_reconciliation_used = bool(
        not candidate_reconciliation.empty
        and candidate_reconciliation[
            "reconciliation_method"
        ]
        .fillna("")
        .astype(str)
        .eq("stereochemistry_insensitive_structure")
        .any()
    )

    stereochemistry_difference_types = ""
    if (
        not candidate_reconciliation.empty
        and "stereochemistry_difference_type"
        in candidate_reconciliation.columns
    ):
        stereochemistry_difference_types = "|".join(
            sorted(
                candidate_reconciliation[
                    "stereochemistry_difference_type"
                ]
                .fillna("")
                .astype(str)
                .loc[lambda s: s.ne("")]
                .unique()
            )
        )


    return {
        "module_ids": module_list,
        "module_names": [compound_name(x) for x in module_list],
        "module_size": len(module_list),
        "module_context_coherence": float(module_score["global_context_coherence"]),
        "module_v31_score": float(module_score["v31_score"]),
        "module_reaction_score": float(module_score["reaction_score"]),
        "module_pathway_score": float(module_score["pathway_score"]),
        "module_network_score": float(module_score["network_score"]),
        "module_structural_score": float(module_score["structural_score"]),
        "module_direct_reaction_coverage": float(module_score["direct_reaction_coverage"]),
        "module_pathway_coverage": float(module_score["pathway_coverage"]),
        "module_mean_network_coverage": float(module_score["mean_network_coverage"]),
        "module_basis": basis_text,
        "module_support_summary": " || ".join(summary_parts),
        "module_evidence_rows": evidence_rows,
        "identity_reconciliation_count": int(len(candidate_reconciliation)),
        "identity_reconciled_frames": reconciled_frames,
        "identity_reconciliation_methods": reconciliation_methods,
        "stereochemistry_reconciliation_used": (
            stereochemistry_reconciliation_used
        ),
        "stereochemistry_difference_type": (
            stereochemistry_difference_types
        ),
    }


def biosynthetic_plausibility_assessment(
    matched: pd.DataFrame,
    chemistry: pd.DataFrame,
    fingerprints: list[Any],
    resolved_edges: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Experimental assessment using the frozen v3.1 evidence model plus
    candidate-specific Module Context Coherence.

    IMPORTANT:
    - Benchmark v3/v3.1 scoring is unchanged.
    - Global Context Coherence is retained/exported for audit.
    - Experimental status uses module coherence so unrelated pathways present
      in the same sample do not automatically penalize one another.
    - Status thresholds remain PROVISIONAL until experimental validation is closed.
    """
    if matched is None or matched.empty:
        return pd.DataFrame(), {}

    id_to_pos = {
        str(record_id): pos
        for pos, record_id in enumerate(
            chemistry["record_id"].astype(str)
        )
    }

    detected_ids = [
        str(x)
        for x in matched["record_id"].astype(str)
        if str(x) in id_to_pos
    ]
    detected_ids = list(dict.fromkeys(detected_ids))

    # Experimental identity reconciliation:
    # collapse equivalent PlantCyc/Atlas frames onto detected Study Annotation IDs
    # before module construction. Benchmark inputs/functions remain untouched.
    experimental_edges, identity_reconciliation = build_experimental_identity_reconciliation(
        chemistry=chemistry,
        resolved_edges=resolved_edges,
        detected_ids=detected_ids,
    )
    if experimental_edges.empty:
        experimental_edges = resolved_edges.copy()

    matched_by_id = {
        str(row["record_id"]): row
        for _, row in matched.iterrows()
    }

    rows: list[dict[str, Any]] = []

    for record_id in detected_ids:
        pos = id_to_pos[record_id]
        chem_row = chemistry.iloc[pos]
        matched_row = matched_by_id.get(record_id, pd.Series(dtype=object))

        all_context_ids = [
            other_id
            for other_id in detected_ids
            if other_id != record_id
        ]

        # Frozen whole-study v3.1 evidence, retained for comparison/audit.
        global_info = _v3_candidate_context_score(
            candidate_id=record_id,
            context_ids=all_context_ids,
            chemistry=chemistry,
            fingerprints=fingerprints,
            resolved_edges=resolved_edges,
            id_to_pos=id_to_pos,
        )

        # Experimental-only candidate-specific biosynthetic module.
        module_info = experimental_module_context(
            candidate_id=record_id,
            detected_ids=detected_ids,
            chemistry=chemistry,
            fingerprints=fingerprints,
            resolved_edges=experimental_edges,
            id_to_pos=id_to_pos,
            reconciliation_table=identity_reconciliation,
        )

        global_v31 = float(global_info["v31_score"])
        global_context = float(
            global_info["global_context_coherence"]
        )

        module_score = float(module_info["module_v31_score"])
        module_context = float(
            module_info["module_context_coherence"]
        )
        module_size = int(module_info["module_size"])

        reaction = float(module_info["module_reaction_score"])
        pathway = float(module_info["module_pathway_score"])
        network = float(module_info["module_network_score"])
        structure = float(module_info["module_structural_score"])

        meaningful_module = bool(
            module_size > 0
            and (
                reaction > 0
                or pathway > 0
                or network > 0
                or module_context > 0
            )
        )
        strong_curated_anchor = bool(
            reaction >= 0.65 or pathway >= 0.70
        )
        broad_module_support = bool(
            module_context >= 0.55 and module_size >= 2
        )

        # Experimental ambiguity: strong local signal but only one-member module,
        # or structure is doing most of the work without curated support.
        one_neighbor_only = bool(
            module_size == 1
            and max(reaction, pathway, network) >= 0.80
        )
        structurally_driven_only = bool(
            structure >= 0.65
            and max(
                reaction,
                pathway,
                network,
                module_context,
            ) < 0.40
        )

        named_biosynthetic = {
            "curated reaction": reaction,
            "pathway": pathway,
            "nearest network": network,
            "module context": module_context,
        }
        evidence_values = list(named_biosynthetic.values())
        evidence_spread = (
            max(evidence_values) - min(evidence_values)
            if evidence_values
            else 0.0
        )
        conflicting_evidence = bool(
            evidence_spread >= 0.65
            and meaningful_module
            and not broad_module_support
        )

        ambiguity_flag = bool(
            one_neighbor_only
            or structurally_driven_only
            or conflicting_evidence
        )

        # ----------------------------------------------------
        # ----------------------------------------------------
        # HIERARCHICAL experimental decision layer — Validation Set v2
        # ----------------------------------------------------
        # The continuous plausibility score remains unchanged and is used for
        # ranking/audit. The categorical state is based on evidence topology.
        module_evidence_rows = module_info.get("module_evidence_rows", []) or []
        direct_detected_supporters = set()

        for evidence_row in module_evidence_rows:
            if not isinstance(evidence_row, dict):
                continue
            direct_reactions = str(
                evidence_row.get("direct_reactions", "") or ""
            ).strip()
            supporter = str(
                evidence_row.get("supporting_compound_name", "")
                or evidence_row.get("supporting_compound_id", "")
                or ""
            ).strip()
            if direct_reactions and supporter:
                direct_detected_supporters.add(supporter)

        direct_anchor_count = len(direct_detected_supporters)

        if not meaningful_module:
            experimental_status = "Biosynthetically unsupported / suspicious"
            status_rank = 4
            status_interpretation = (
                "No meaningful curated biosynthetic support was recovered for "
                "this annotation among the observed study compounds. This is a "
                "review flag, not proof that the chemical identification is wrong."
            )
        elif ambiguity_flag:
            experimental_status = "Ambiguous"
            status_rank = 3
            status_interpretation = (
                "Meaningful biosynthetic support exists, but conflicting, "
                "non-specific, or insufficiently discriminating evidence prevents "
                "a unique interpretation."
            )
        elif direct_anchor_count >= 2:
            experimental_status = "Biosynthetically supported"
            status_rank = 1
            status_interpretation = (
                "The annotation is supported by multiple direct curated "
                "biosynthetic relationships with compounds detected in the same "
                "study, without a relevant ambiguity flag."
            )
        else:
            experimental_status = "Plausible"
            status_rank = 2
            status_interpretation = (
                "The annotation is biosynthetically compatible with the observed "
                "metabolome, but support is based on a single direct anchor, "
                "pathway/module context, or more distant curated network relationships."
            )

        strongest_components = {
            **named_biosynthetic,
            "structure": structure,
        }
        strongest_evidence = max(
            strongest_components,
            key=strongest_components.get,
        )
        limiting_biosynthetic_evidence = min(
            named_biosynthetic,
            key=named_biosynthetic.get,
        )

        output = {
            "record_id": record_id,
            "name": str(chem_row.get("name", "")),

            # Experimental decision layer
            "experimental_status": experimental_status,
            "status_rank": status_rank,
            "status_thresholds": "Hierarchical Validation Set v2 interpretation — no categorical score cutoff",
            "module_biosynthetic_plausibility": module_score,
            "status_interpretation": status_interpretation,
            "ambiguity_flag": ambiguity_flag,
            "direct_anchor_count_for_status": direct_anchor_count,
            "direct_anchor_supporters_for_status": " | ".join(
                sorted(direct_detected_supporters)
            ),
            "experimental_status_rule": "hierarchical_validation_v2",
            "strongest_evidence": strongest_evidence,
            "limiting_biosynthetic_evidence": (
                limiting_biosynthetic_evidence
            ),

            # NEW experimental module context
            "module_context_coherence": module_context,
            "module_size": module_size,
            "module_member_ids": "|".join(
                module_info["module_ids"]
            ),
            "module_member_names": "|".join(module_info.get("module_names", [])),
            "module_basis": module_info["module_basis"],
            "identity_reconciliation_count": int(
                module_info.get("identity_reconciliation_count", 0)
            ),
            "identity_reconciled_frames": str(
                module_info.get("identity_reconciled_frames", "")
            ),
            "identity_reconciliation_methods": str(
                module_info.get("identity_reconciliation_methods", "")
            ),
            "stereochemistry_reconciliation_used": bool(
                module_info.get(
                    "stereochemistry_reconciliation_used",
                    False,
                )
            ),
            "stereochemistry_difference_type": str(
                module_info.get(
                    "stereochemistry_difference_type",
                    "",
                )
            ),
            "stereochemistry_interpretation": (
                (
                    "The biosynthetic frame reconciliation required ignoring "
                    "tetrahedral stereochemistry; the experimental annotation "
                    "does not establish the specific chiral configuration."
                )
                if "unspecified_tetrahedral_stereochemistry"
                in str(
                    module_info.get(
                        "stereochemistry_difference_type",
                        "",
                    )
                )
                else (
                    "The biosynthetic frame reconciliation required ignoring "
                    "double-bond geometry; the experimental annotation does "
                    "not establish the specific E/Z geometry."
                )
                if "unspecified_double_bond_geometry"
                in str(
                    module_info.get(
                        "stereochemistry_difference_type",
                        "",
                    )
                )
                else (
                    "The biosynthetic frame reconciliation required ignoring "
                    "both tetrahedral stereochemistry and double-bond geometry; "
                    "those stereochemical assignments are not established."
                )
                if "tetrahedral_and_double_bond_stereochemistry"
                in str(
                    module_info.get(
                        "stereochemistry_difference_type",
                        "",
                    )
                )
                else (
                    "The biosynthetic frame reconciliation required ignoring "
                    "stereochemistry, but the difference could not be "
                    "classified more specifically."
                )
                if bool(
                    module_info.get(
                        "stereochemistry_reconciliation_used",
                        False,
                    )
                )
                else ""
            ),
            "module_support_summary": module_info.get("module_support_summary", ""),
            "module_evidence_json": json.dumps(
                module_info.get("module_evidence_rows", []), ensure_ascii=False
            ),
            "module_curated_reaction_support": reaction,
            "module_pathway_score": pathway,
            "module_nearest_network_score": network,
            "module_structural_context_score": structure,
            "module_direct_reaction_coverage": float(
                module_info["module_direct_reaction_coverage"]
            ),
            "module_pathway_coverage": float(
                module_info["module_pathway_coverage"]
            ),
            "module_mean_network_coverage": float(
                module_info["module_mean_network_coverage"]
            ),

            # Frozen whole-study v3.1 retained for audit/comparison
            "global_v31_biosynthetic_plausibility": global_v31,
            "global_context_coherence": global_context,
            "global_curated_reaction_support": float(
                global_info["reaction_score"]
            ),
            "global_pathway_score": float(
                global_info["pathway_score"]
            ),
            "global_nearest_network_score": float(
                global_info["network_score"]
            ),
            "global_structural_context_score": float(
                global_info["structural_score"]
            ),

            # Matching / provenance
            "match_method": str(
                matched_row.get("match_method", "")
            ),

            # Classification remains descriptive only
            "class": str(chem_row.get("class", "")),
            "superclass": str(
                chem_row.get("superclass", "")
            ),
            "plantcyc_types": str(
                chem_row.get("types", "")
            ),
            "classification_role": (
                "Descriptive context only — not used in experimental score"
            ),

            # Diagnostics
            "one_neighbor_only": one_neighbor_only,
            "conflicting_evidence": conflicting_evidence,
            "structurally_driven_only": structurally_driven_only,
            "evidence_spread": evidence_spread,
        }

        # Preserve study validation metadata if supplied.
        for study_col in [
            "study_expected_state",
            "study_validation_role",
            "study_expected_rationale",
            "study_fold_change",
            "study_p_value",
            "study_vip",
        ]:
            if study_col in matched_row.index:
                output[study_col] = matched_row.get(study_col, "")

        if "study_expected_state" in output:
            expected = str(output["study_expected_state"]).strip()
            output["validation_state_match"] = (
                bool(expected)
                and expected == experimental_status
            )

        rows.append(output)

    result = pd.DataFrame(rows)
    if result.empty:
        return result, {}

    result = result.sort_values(
        [
            "status_rank",
            "module_biosynthetic_plausibility",
            "name",
        ],
        ascending=[True, False, True],
    ).reset_index(drop=True)

    summary = {
        "n_detected": len(result),
        "biosynthetically_supported": int(
            result["experimental_status"]
            .eq("Biosynthetically supported")
            .sum()
        ),
        "plausible": int(
            result["experimental_status"]
            .eq("Plausible")
            .sum()
        ),
        "ambiguous": int(
            result["experimental_status"]
            .eq("Ambiguous")
            .sum()
        ),
        "unsupported_suspicious": int(
            result["experimental_status"]
            .eq(
                "Biosynthetically unsupported / suspicious"
            )
            .sum()
        ),
        "mean_module_score": float(
            result["module_biosynthetic_plausibility"].mean()
        ),
        "mean_module_context_coherence": float(
            result["module_context_coherence"].mean()
        ),
        "mean_global_context_coherence": float(
            result["global_context_coherence"].mean()
        ),
        "supported_or_plausible_fraction": float(
            result["experimental_status"]
            .isin(
                [
                    "Biosynthetically supported",
                    "Plausible",
                ]
            )
            .mean()
        ),
        "review_flag_fraction": float(
            result["experimental_status"]
            .isin(
                [
                    "Ambiguous",
                    "Biosynthetically unsupported / suspicious",
                ]
            )
            .mean()
        ),
        "normalized_or_alias_matches": int(
            result["match_method"]
            .isin(["normalized_name", "database_alias"])
            .sum()
        ),
        "identity_reconciled_compounds": int(
            result.get(
                "identity_reconciliation_count",
                pd.Series(0, index=result.index),
            ).gt(0).sum()
        ),
        "identity_reconciled_frames": int(
            len(
                identity_reconciliation.loc[
                    identity_reconciliation.get(
                        "reconciled",
                        pd.Series(False, index=identity_reconciliation.index),
                    ).astype(bool)
                ]
            )
            if isinstance(identity_reconciliation, pd.DataFrame)
            and not identity_reconciliation.empty
            else 0
        ),
    }

    if "validation_state_match" in result.columns:
        evaluable = result.loc[
            result["study_expected_state"]
            .fillna("")
            .astype(str)
            .str.strip()
            .ne("")
        ]
        if not evaluable.empty:
            summary["validation_compounds"] = int(
                len(evaluable)
            )
            summary["validation_exact_agreement"] = float(
                evaluable["validation_state_match"].mean()
            )

    return result, summary




def experimental_unsupported_coverage_audit(
    results: pd.DataFrame,
    matched: pd.DataFrame,
    chemistry: pd.DataFrame,
    plantcyc_reference: pd.DataFrame,
    curated_edges: pd.DataFrame,
    identity_reconciliation: pd.DataFrame | None = None,
    module_distance_cutoff: int = 3,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Explain WHY experimentally matched annotations ended with module_size == 0.

    This is a diagnostic coverage audit only. It does not alter Engine v3.1,
    module construction, reconciliation, direct anchors, scores, thresholds, or
    experimental states.

    Audit hierarchy
    ---------------
    A. Not represented in PlantCyc
       No conservative identity-equivalent PlantCyc frame can be found.

    B. PlantCyc compound without curated network context
       A PlantCyc identity exists, but none of its frames participates in a
       curated reaction/pathway edge available to the Atlas.

    C. Curated biosynthetic context present, but absent from study context
       The PlantCyc identity participates in the curated network, but no other
       observed compound is reachable within the experimental module distance.

    D. Potential identity-reconciliation gap
       A connected PlantCyc identity and a nearby observed PlantCyc context are
       present, yet the experimental module is still empty. This is a software /
       identity-integration review flag, not a biological conclusion.
    """
    if results is None or results.empty:
        return pd.DataFrame(), {}
    if plantcyc_reference is None or plantcyc_reference.empty:
        return pd.DataFrame(), {}

    # Audit exactly the compounds for which the experimental module is absent.
    module_sizes = pd.to_numeric(
        results.get("module_size", pd.Series(0, index=results.index)),
        errors="coerce",
    ).fillna(0)
    audit_cases = results.loc[module_sizes.eq(0)].copy()
    if audit_cases.empty:
        return pd.DataFrame(), {
            "compounds_without_module_support": 0,
            "not_represented_in_plantcyc": 0,
            "plantcyc_without_curated_network_context": 0,
            "curated_context_absent_from_study_context": 0,
            "potential_identity_reconciliation_gap": 0,
        }

    chem_by_id = {
        str(row.get("record_id", "")).strip(): row
        for _, row in chemistry.iterrows()
        if str(row.get("record_id", "")).strip()
    }
    pc_by_id = {
        str(row.get("record_id", "")).strip(): row
        for _, row in plantcyc_reference.iterrows()
        if str(row.get("record_id", "")).strip()
    }

    # Conservative PlantCyc identity indices. Multiple frames are retained;
    # they may represent legitimate PlantCyc identity/frame duplication.
    pc_indices: dict[str, dict[str, set[str]]] = {
        "inchikey": defaultdict(set),
        "canonical_smiles": defaultdict(set),
        "parent_smiles": defaultdict(set),
        "stereo_parent": defaultdict(set),
        "name": defaultdict(set),
    }

    pc_alias_columns = [
        col for col in plantcyc_reference.columns
        if str(col).casefold() in {
            "synonym", "synonyms", "common_name", "common_names",
            "systematic_name", "alternative_name", "alternative_names",
            "aliases", "names", "common_name_raw",
        }
        or "synonym" in str(col).casefold()
    ]

    for frame_id, row in pc_by_id.items():
        ikey = str(row.get("inchikey", "") or "").strip().upper()
        if ikey and ikey != "NAN":
            pc_indices["inchikey"][ikey].add(frame_id)

        smiles = str(row.get("smiles", "") or "").strip()
        canonical = canonicalize_smiles_value(smiles)
        parent = canonical_parent_smiles_for_identity(smiles)
        stereo_parent = stereochemistry_insensitive_parent_smiles(smiles)
        if canonical:
            pc_indices["canonical_smiles"][canonical].add(frame_id)
        if parent:
            pc_indices["parent_smiles"][parent].add(frame_id)
        if stereo_parent:
            pc_indices["stereo_parent"][stereo_parent].add(frame_id)

        primary = normalize_identity_name(row.get("name", ""))
        if primary:
            pc_indices["name"][primary].add(frame_id)
        for col in pc_alias_columns:
            raw = str(row.get(col, "") or "").strip()
            if not raw or raw.casefold() == "nan":
                continue
            for alias in re.split(r"[|;]", raw):
                key = normalize_identity_name(alias)
                if key:
                    pc_indices["name"][key].add(frame_id)

    def pc_identity_for_chem_row(row: pd.Series | dict[str, Any]) -> tuple[list[str], str, str]:
        """Return PlantCyc frame IDs, method, and token using conservative priority."""
        ikey = str(row.get("inchikey", "") or "").strip().upper()
        if ikey and ikey != "NAN":
            hits = sorted(pc_indices["inchikey"].get(ikey, set()))
            if hits:
                return hits, "exact_inchikey", ikey

        smiles = str(row.get("smiles", "") or "").strip()
        canonical = canonicalize_smiles_value(smiles)
        if canonical:
            hits = sorted(pc_indices["canonical_smiles"].get(canonical, set()))
            if hits:
                return hits, "canonical_smiles", canonical

        parent = canonical_parent_smiles_for_identity(smiles)
        if parent:
            hits = sorted(pc_indices["parent_smiles"].get(parent, set()))
            if hits:
                return hits, "charge_normalized_smiles", parent

        stereo_parent = stereochemistry_insensitive_parent_smiles(smiles)
        if stereo_parent:
            hits = sorted(pc_indices["stereo_parent"].get(stereo_parent, set()))
            if hits:
                return hits, "stereochemistry_insensitive_structure", stereo_parent

        # Name is deliberately last. When both structures are available, a
        # name-only hit must also be structurally compatible; this prevents
        # generic stereochemical words such as alpha/beta from creating identity.
        name_key = normalize_identity_name(row.get("name", ""))
        weak_name_tokens = {
            "alpha", "beta", "gamma", "delta", "cis", "trans",
            "d", "l", "dl", "r", "s", "rs", "sr",
        }
        if name_key and name_key not in weak_name_tokens and len(name_key) >= 4:
            candidates = sorted(pc_indices["name"].get(name_key, set()))
            if candidates:
                accepted = []
                row_stereo = stereo_parent
                for frame_id in candidates:
                    pc_row = pc_by_id.get(frame_id)
                    if pc_row is None:
                        continue
                    pc_smiles = str(pc_row.get("smiles", "") or "").strip()
                    pc_stereo = stereochemistry_insensitive_parent_smiles(pc_smiles)
                    if row_stereo and pc_stereo:
                        if row_stereo == pc_stereo:
                            accepted.append(frame_id)
                    else:
                        accepted.append(frame_id)
                if accepted:
                    return sorted(set(accepted)), "normalized_name_or_alias_guarded", name_key

        return [], "not_found", ""

    # Build the full raw PlantCyc curated graph, rather than only the currently
    # displayed Atlas subgraph. This lets the audit distinguish database/network
    # coverage from study-context coverage.
    pc_graph = nx.Graph()
    node_pathways: dict[str, set[str]] = defaultdict(set)
    node_reactions: dict[str, set[str]] = defaultdict(set)
    node_reaction_ids: dict[str, set[str]] = defaultdict(set)

    source_id_col = "source_id" if "source_id" in curated_edges.columns else "source"
    target_id_col = "target_id" if "target_id" in curated_edges.columns else "target"

    for _, edge in curated_edges.iterrows():
        src = str(edge.get(source_id_col, "") or "").strip()
        tgt = str(edge.get(target_id_col, "") or "").strip()
        if not src or not tgt:
            continue
        pc_graph.add_edge(src, tgt)
        pathway = str(edge.get("pathway", "") or "").strip()
        reaction = str(edge.get("reaction", "") or "").strip()
        reaction_id = str(edge.get("reaction_id", "") or "").strip()
        for node in (src, tgt):
            if pathway:
                node_pathways[node].add(pathway)
            if reaction:
                node_reactions[node].add(reaction)
            if reaction_id:
                node_reaction_ids[node].add(reaction_id)

    # Map every detected study compound to its conservative PlantCyc identity.
    detected_record_ids = [
        str(x).strip()
        for x in matched.get("record_id", pd.Series(dtype=str)).fillna("").astype(str)
        if str(x).strip()
    ]
    detected_pc: dict[str, dict[str, Any]] = {}
    for rid in detected_record_ids:
        chem_row = chem_by_id.get(rid)
        if chem_row is None:
            continue
        frames, method, token = pc_identity_for_chem_row(chem_row)
        detected_pc[rid] = {
            "frames": frames,
            "method": method,
            "token": token,
            "name": str(chem_row.get("name", "") or "").strip() or rid,
        }

    # Reconciliation rows already created by the unchanged experimental layer.
    reconciliation = identity_reconciliation.copy() if isinstance(identity_reconciliation, pd.DataFrame) else pd.DataFrame()

    def reconciliation_info(record_id: str, frames: list[str]) -> tuple[bool, str, str]:
        if not frames:
            return False, "", ""
        # A detected PlantCyc frame is already the curated identity and does not
        # require an explicit collapse row.
        if record_id in frames and record_id in pc_by_id:
            return True, "same_plantcyc_frame", record_id
        if reconciliation.empty or "detected_record_id" not in reconciliation.columns:
            return False, "not_recorded", ""
        subset = reconciliation.loc[
            reconciliation["detected_record_id"].fillna("").astype(str).eq(record_id)
            & reconciliation.get(
                "curated_frame_id", pd.Series("", index=reconciliation.index)
            ).fillna("").astype(str).isin(frames)
        ].copy()
        if subset.empty:
            return False, "not_recorded", ""
        reconciled_mask = subset.get(
            "reconciled", pd.Series(False, index=subset.index)
        ).fillna(False).astype(bool)
        same_mask = subset.get(
            "reconciliation_method", pd.Series("", index=subset.index)
        ).fillna("").astype(str).eq("same_record_id")
        ok = bool((reconciled_mask | same_mask).any())
        methods = " | ".join(sorted(set(
            subset.get("reconciliation_method", pd.Series("", index=subset.index))
            .fillna("").astype(str).loc[lambda s: s.ne("")]
        )))
        mapped_frames = " | ".join(sorted(set(
            subset.get("curated_frame_id", pd.Series("", index=subset.index))
            .fillna("").astype(str).loc[lambda s: s.ne("")]
        )))
        return ok, methods, mapped_frames

    def frame_name(frame_id: str) -> str:
        row = pc_by_id.get(frame_id)
        if row is None:
            return frame_id
        return str(row.get("name", "") or "").strip() or frame_id

    rows: list[dict[str, Any]] = []

    for _, result_row in audit_cases.iterrows():
        rid = str(result_row.get("record_id", "") or "").strip()
        chem_row = chem_by_id.get(rid)
        compound_name = str(result_row.get("name", "") or "").strip() or rid
        if chem_row is None:
            frames, identity_method, identity_token = [], "not_found", ""
        else:
            frames, identity_method, identity_token = pc_identity_for_chem_row(chem_row)

        connected_frames = [
            frame for frame in frames
            if frame in pc_graph and pc_graph.degree(frame) > 0
        ]

        pathways = sorted({p for frame in connected_frames for p in node_pathways.get(frame, set())})
        reactions = sorted({r for frame in connected_frames for r in node_reactions.get(frame, set())})
        reaction_ids = sorted({r for frame in connected_frames for r in node_reaction_ids.get(frame, set())})

        reconciliation_ok, reconciliation_methods, reconciled_frames = reconciliation_info(rid, frames)

        nearest_record_id = ""
        nearest_name = ""
        nearest_frame = ""
        nearest_distance: int | None = None
        nearest_path: list[str] = []

        # Other detected compounds only. The same annotation's alternative
        # PlantCyc frames are explicitly excluded as contextual support.
        other_frame_to_records: dict[str, set[str]] = defaultdict(set)
        for other_rid, info in detected_pc.items():
            if other_rid == rid:
                continue
            for frame in info.get("frames", []):
                if frame in pc_graph:
                    other_frame_to_records[frame].add(other_rid)

        if connected_frames and other_frame_to_records:
            target_frames = set(other_frame_to_records)
            best = None
            for start_frame in connected_frames:
                try:
                    lengths = nx.single_source_shortest_path_length(pc_graph, start_frame)
                except Exception:
                    continue
                for target_frame in target_frames:
                    distance = lengths.get(target_frame)
                    if distance is None or distance <= 0:
                        continue
                    candidate = (int(distance), start_frame, target_frame)
                    if best is None or candidate[0] < best[0]:
                        best = candidate
            if best is not None:
                nearest_distance, start_frame, nearest_frame = best
                record_candidates = sorted(other_frame_to_records.get(nearest_frame, set()))
                nearest_record_id = record_candidates[0] if record_candidates else ""
                nearest_name = detected_pc.get(nearest_record_id, {}).get("name", nearest_record_id)
                try:
                    nearest_path = [str(x) for x in nx.shortest_path(pc_graph, start_frame, nearest_frame)]
                except Exception:
                    nearest_path = []

        # Hierarchical diagnostic outcome. D is intentionally a pipeline-review
        # flag: if the raw curated network contains a study neighbor within the
        # exact module cutoff but the module is still zero, coverage exists and
        # the integration layer deserves inspection.
        if not frames:
            audit_outcome = "Not represented in PlantCyc"
            audit_code = "A"
            interpretation = (
                "No conservative PlantCyc identity equivalent was found. The "
                "current Atlas knowledge base cannot assess biosynthetic support "
                "for this annotation; absence of support is not evidence against identity."
            )
        elif not connected_frames:
            audit_outcome = "PlantCyc compound without curated network context"
            audit_code = "B"
            interpretation = (
                "A PlantCyc identity exists, but no matched PlantCyc frame participates "
                "in a curated reaction/pathway edge used by the Atlas. This is primarily "
                "a curated-network coverage limitation."
            )
        elif nearest_distance is not None and nearest_distance <= module_distance_cutoff:
            audit_outcome = "Potential identity-reconciliation gap"
            audit_code = "D"
            interpretation = (
                f"A PlantCyc identity is connected to another detected compound within "
                f"{nearest_distance} curated network step(s), yet the experimental module "
                "is empty. Review identity reconciliation / endpoint integration before "
                "drawing a biological conclusion."
            )
        else:
            audit_outcome = "Curated biosynthetic context present, but absent from study context"
            audit_code = "C"
            if nearest_distance is None:
                distance_text = "no other detected PlantCyc identity is reachable in the curated graph"
            else:
                distance_text = (
                    f"the nearest other detected PlantCyc identity is {nearest_distance} "
                    f"step(s) away, beyond the module cutoff of {module_distance_cutoff}"
                )
            interpretation = (
                "The compound is represented in the curated PlantCyc reaction network, but "
                f"{distance_text}. This is a study-context limitation, not a database-identity failure."
            )

        rows.append({
            "record_id": rid,
            "name": compound_name,
            "experimental_status": str(result_row.get("experimental_status", "") or ""),
            "module_size": int(safe_float(result_row.get("module_size", 0), 0)),
            "plantcyc_identity_found": bool(frames),
            "plantcyc_identity_method": identity_method,
            "plantcyc_identity_token": identity_token,
            "plantcyc_frame_count": len(frames),
            "plantcyc_frame_ids": " | ".join(frames),
            "plantcyc_frame_names": " | ".join(frame_name(x) for x in frames),
            "connected_plantcyc_frame_count": len(connected_frames),
            "connected_plantcyc_frame_ids": " | ".join(connected_frames),
            "curated_reaction_count": len(reactions),
            "curated_reaction_id_count": len(reaction_ids),
            "curated_pathway_count": len(pathways),
            "curated_pathways": " | ".join(pathways),
            "identity_reconciliation_recorded": bool(reconciliation_ok),
            "identity_reconciliation_methods": reconciliation_methods,
            "identity_reconciled_frames": reconciled_frames,
            "nearest_detected_record_id": nearest_record_id,
            "nearest_detected_name": nearest_name,
            "nearest_detected_plantcyc_frame": nearest_frame,
            "nearest_detected_network_distance": (
                nearest_distance if nearest_distance is not None else np.nan
            ),
            "nearest_detected_path_ids": " -> ".join(nearest_path),
            "nearest_detected_path_names": " -> ".join(frame_name(x) for x in nearest_path),
            "module_distance_cutoff": module_distance_cutoff,
            "audit_code": audit_code,
            "audit_outcome": audit_outcome,
            "audit_interpretation": interpretation,
        })

    audit = pd.DataFrame(rows)
    if audit.empty:
        return audit, {}

    order = {"D": 1, "B": 2, "A": 3, "C": 4}
    audit["audit_priority"] = audit["audit_code"].map(order).fillna(9).astype(int)
    audit = audit.sort_values(
        ["audit_priority", "audit_code", "name"],
        ascending=[True, True, True],
    ).reset_index(drop=True)

    counts = audit["audit_code"].value_counts().to_dict()
    summary = {
        "compounds_without_module_support": int(len(audit)),
        "not_represented_in_plantcyc": int(counts.get("A", 0)),
        "plantcyc_without_curated_network_context": int(counts.get("B", 0)),
        "curated_context_absent_from_study_context": int(counts.get("C", 0)),
        "potential_identity_reconciliation_gap": int(counts.get("D", 0)),
        "module_distance_cutoff": int(module_distance_cutoff),
    }
    return audit, summary


def experimental_biosynthetic_assessability(
    results: pd.DataFrame,
    unsupported_coverage_audit: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """
    Add an orthogonal Biosynthetic assessability layer without changing score/status.

    Assessability answers a different question from experimental_status:
    does the current PlantCyc/Atlas knowledge base contain enough curated
    information to interpret the biosynthetic-support result?

    Rules are derived directly from the coverage audit:
      * module_size > 0 -> Assessable
      * audit A -> Not assessable
      * audit B -> Partially assessable
      * audit C -> Assessable
      * audit D -> Partially assessable (software/integration review)

    No plausibility score, module, direct-anchor count, ambiguity flag, threshold,
    or experimental status is modified.
    """
    if results is None or results.empty:
        return pd.DataFrame(), pd.DataFrame(), {}

    out = results.copy()
    audit_by_id: dict[str, dict[str, Any]] = {}
    if unsupported_coverage_audit is not None and not unsupported_coverage_audit.empty:
        for _, row in unsupported_coverage_audit.iterrows():
            rid = str(row.get("record_id", "") or "").strip()
            if rid:
                audit_by_id[rid] = row.to_dict()

    assessability = []
    basis_codes = []
    reasons = []
    knowledge_flags = []

    for _, row in out.iterrows():
        rid = str(row.get("record_id", "") or "").strip()
        module_size = int(safe_float(row.get("module_size", 0), 0))
        audit_row = audit_by_id.get(rid, {})
        audit_code = str(audit_row.get("audit_code", "") or "").strip().upper()

        if module_size > 0:
            label = "Assessable"
            basis = "MODULE"
            reason = (
                "Curated PlantCyc/Atlas context is available and at least one "
                "study-level biosynthetic module connection was established."
            )
            knowledge = True
        elif audit_code == "A":
            label = "Not assessable"
            basis = "A"
            reason = (
                "No conservative identity-equivalent PlantCyc frame was found. "
                "The current knowledge base is insufficient to judge biosynthetic support."
            )
            knowledge = False
        elif audit_code == "B":
            label = "Partially assessable"
            basis = "B"
            reason = (
                "The compound is represented in PlantCyc, but the matched frame lacks "
                "usable curated reaction/pathway context in the Atlas."
            )
            knowledge = False
        elif audit_code == "C":
            label = "Assessable"
            basis = "C"
            reason = (
                "The compound is represented in the curated PlantCyc network, but no "
                "other detected compound falls within the frozen module-distance cutoff. "
                "This absence of local study context is itself assessable."
            )
            knowledge = True
        elif audit_code == "D":
            label = "Partially assessable"
            basis = "D"
            reason = (
                "Curated context appears to exist, but the empty module conflicts with the "
                "raw network audit. Identity/integration should be reviewed before interpretation."
            )
            knowledge = False
        else:
            # Conservative fallback for legacy/incomplete sessions. This does not
            # affect status and makes missing audit provenance explicit.
            label = "Partially assessable"
            basis = "UNRESOLVED"
            reason = (
                "Assessability could not be fully resolved from the current coverage-audit provenance."
            )
            knowledge = False

        assessability.append(label)
        basis_codes.append(basis)
        reasons.append(reason)
        knowledge_flags.append(bool(knowledge))

    out["biosynthetic_assessability"] = assessability
    out["biosynthetic_assessability_basis"] = basis_codes
    out["biosynthetic_assessability_reason"] = reasons
    out["biosynthetic_knowledge_sufficient"] = knowledge_flags
    out["biosynthetic_assessability_rule"] = "coverage_audit_orthogonal_v1"

    preferred = [
        "record_id", "name", "experimental_status",
        "module_biosynthetic_plausibility", "module_size",
        "biosynthetic_assessability", "biosynthetic_assessability_basis",
        "biosynthetic_assessability_reason", "biosynthetic_knowledge_sufficient",
        "biosynthetic_assessability_rule",
    ]
    table = out[[c for c in preferred if c in out.columns]].copy()

    counts = out["biosynthetic_assessability"].value_counts().to_dict()
    summary = {
        "total_compounds": int(len(out)),
        "assessable": int(counts.get("Assessable", 0)),
        "partially_assessable": int(counts.get("Partially assessable", 0)),
        "not_assessable": int(counts.get("Not assessable", 0)),
        "rule": "coverage_audit_orthogonal_v1",
    }
    return out, table, summary


def experimental_module_evidence_table(results: pd.DataFrame) -> pd.DataFrame:
    """Expand module evidence to one human-readable row per supporting relation."""
    if results is None or results.empty or "module_evidence_json" not in results.columns:
        return pd.DataFrame()
    rows = []
    for _, r in results.iterrows():
        try:
            evidence = json.loads(str(r.get("module_evidence_json", "[]") or "[]"))
        except Exception:
            evidence = []
        for item in evidence if isinstance(evidence, list) else []:
            if isinstance(item, dict):
                rows.append({
                    "experimental_status": str(r.get("experimental_status", "")),
                    "module_biosynthetic_plausibility": safe_float(r.get("module_biosynthetic_plausibility", 0.0)),
                    "module_context_coherence": safe_float(r.get("module_context_coherence", 0.0)),
                    **item,
                })
    if not rows:
        return pd.DataFrame()
    out = pd.DataFrame(rows)
    preferred = [
        "candidate_name", "supporting_compound_name", "evidence_type",
        "network_distance", "shared_pathways", "direct_reactions",
        "direct_enzymes", "shortest_path_names", "path_reactions",
        "path_pathways", "experimental_status",
        "module_biosynthetic_plausibility", "module_context_coherence",
        "candidate_id", "supporting_compound_id", "direct_reaction_ids",
        "direct_edge_pathways", "shortest_path_ids",
    ]
    cols = [c for c in preferred if c in out.columns]
    return out[cols + [c for c in out.columns if c not in cols]].sort_values(
        ["candidate_name", "network_distance", "supporting_compound_name"],
        na_position="last",
    ).reset_index(drop=True)


def experimental_plausibility_diagnostics(
    results: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build audit tables for experimental plausibility results.

    This function does NOT change any score, weight, threshold, or status.
    It only explains why the current experimental result was produced.
    """
    if results is None or results.empty:
        return pd.DataFrame(), pd.DataFrame()

    df = results.copy()

    def num(col: str) -> pd.Series:
        if col not in df.columns:
            return pd.Series(0.0, index=df.index, dtype=float)
        return pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    module_score = num("module_biosynthetic_plausibility")
    module_context = num("module_context_coherence")
    global_context = num("global_context_coherence")
    module_size = num("module_size")
    reaction = num("module_curated_reaction_support")
    pathway = num("module_pathway_score")
    network = num("module_nearest_network_score")
    structure = num("module_structural_context_score")

    df["module_vs_global_context_delta"] = (
        module_context - global_context
    )
    df["support_is_local_only"] = (
        module_size.le(1)
        & pd.concat([reaction, pathway, network], axis=1).max(axis=1).ge(0.80)
    )
    df["no_module_context"] = module_size.eq(0)
    df["small_module"] = module_size.le(2)
    df["high_structure_low_biosynthesis"] = (
        structure.ge(0.65)
        & pd.concat(
            [reaction, pathway, network, module_context],
            axis=1,
        ).max(axis=1).lt(0.40)
    )

    if "study_expected_state" in df.columns:
        expected = (
            df["study_expected_state"]
            .fillna("")
            .astype(str)
            .str.strip()
        )
        df["expected_state_disagreement"] = (
            expected.ne("")
            & expected.ne(
                df["experimental_status"].fillna("").astype(str)
            )
        )
    else:
        df["expected_state_disagreement"] = False

    # Human-readable diagnostic reason.
    reasons = []
    for _, row in df.iterrows():
        reason_parts = []

        if bool(row.get("no_module_context", False)):
            reason_parts.append(
                "No observed compound was connected to this annotation by direct curated reaction, shared pathway, or curated-network distance ≤3."
            )

        if bool(row.get("support_is_local_only", False)):
            reason_parts.append(
                "Strong support is concentrated in a very small/local module."
            )

        if bool(row.get("high_structure_low_biosynthesis", False)):
            reason_parts.append(
                "Structural similarity is high but curated biosynthetic evidence is weak."
            )

        delta = float(row.get("module_vs_global_context_delta", 0.0) or 0.0)
        if delta >= 0.20:
            reason_parts.append(
                "Module coherence is substantially stronger than whole-study global coherence."
            )
        elif delta <= -0.20:
            reason_parts.append(
                "Whole-study global coherence is stronger than the candidate-specific module coherence."
            )

        if bool(row.get("expected_state_disagreement", False)):
            reason_parts.append(
                "Experimental status disagrees with the pre-defined expected validation state."
            )

        if not reason_parts:
            reason_parts.append(
                "No major diagnostic flag detected; inspect module members and evidence components for interpretation."
            )

        reasons.append(" ".join(reason_parts))

    df["diagnostic_summary"] = reasons

    # Compact diagnostic table.
    diagnostic_columns = [
        col for col in [
            "record_id",
            "name",
            "match_method",
            "experimental_status",
            "study_expected_state",
            "module_biosynthetic_plausibility",
            "module_context_coherence",
            "global_context_coherence",
            "module_vs_global_context_delta",
            "module_size",
            "module_member_ids",
            "module_member_names",
            "module_support_summary",
            "module_basis",
            "module_curated_reaction_support",
            "module_pathway_score",
            "module_nearest_network_score",
            "module_structural_context_score",
            "no_module_context",
            "small_module",
            "support_is_local_only",
            "high_structure_low_biosynthesis",
            "expected_state_disagreement",
            "diagnostic_summary",
        ] if col in df.columns
    ]
    diagnostics = df[diagnostic_columns].copy()

    # Cases requiring review.
    review_mask = (
        df["no_module_context"]
        | df["support_is_local_only"]
        | df["high_structure_low_biosynthesis"]
        | df["expected_state_disagreement"]
        | (
            df["experimental_status"]
            .fillna("")
            .astype(str)
            .isin(
                [
                    "Ambiguous",
                    "Biosynthetically unsupported / suspicious",
                ]
            )
        )
        | (
            df["experimental_status"]
            .fillna("")
            .astype(str)
            .eq("Biosynthetically supported")
            & df["small_module"]
        )
    )

    review = df.loc[review_mask].copy()

    def review_priority(row: pd.Series) -> int:
        if bool(row.get("no_module_context", False)):
            return 1
        if str(row.get("experimental_status", "")) == "Biosynthetically unsupported / suspicious":
            return 2
        if bool(row.get("expected_state_disagreement", False)):
            return 3
        if bool(row.get("support_is_local_only", False)):
            return 4
        if str(row.get("experimental_status", "")) == "Ambiguous":
            return 5
        return 6

    if not review.empty:
        review["review_priority"] = review.apply(
            review_priority,
            axis=1,
        )
        review = review.sort_values(
            [
                "review_priority",
                "module_biosynthetic_plausibility",
            ],
            ascending=[True, True],
        ).reset_index(drop=True)

        review_cols = [
            col for col in [
                "review_priority",
                "record_id",
                "name",
                "experimental_status",
                "study_expected_state",
                "match_method",
                "module_biosynthetic_plausibility",
                "module_context_coherence",
                "global_context_coherence",
                "module_vs_global_context_delta",
                "module_size",
                "module_member_ids",
                "module_member_names",
                "module_support_summary",
                "module_basis",
                "module_curated_reaction_support",
                "module_pathway_score",
                "module_nearest_network_score",
                "module_structural_context_score",
                "no_module_context",
                "support_is_local_only",
                "expected_state_disagreement",
                "diagnostic_summary",
            ] if col in review.columns
        ]
        review = review[review_cols]

    return diagnostics, review







def classify_direct_anchor_evidence(
    row: pd.Series | dict[str, Any],
) -> dict[str, Any]:
    """
    Objective decomposition of direct curated biosynthetic evidence.

    Diagnostic only. This does not alter Engine scores, thresholds, modules,
    ambiguity logic, or calculated experimental states.

    Categories
    ----------
    multiple direct anchors
        Two or more detected compounds are connected to the candidate by direct
        curated biosynthetic reactions.

    single direct anchor
        Exactly one detected compound is connected by a direct curated reaction.

    no direct anchor
        No detected compound is connected by a direct curated reaction.

    Context reinforcement is intentionally kept separate from this category.
    """
    raw = str(row.get("module_evidence_json", "") or "")
    evidence = []
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            evidence = [x for x in parsed if isinstance(x, dict)]
    except Exception:
        evidence = []

    direct_supporters = set()
    pathway_supporters = set()

    for ev in evidence:
        supporter = str(
            ev.get("supporting_compound_name", "")
            or ev.get("supporting_compound_id", "")
        ).strip()
        if not supporter:
            continue

        direct_reactions = str(ev.get("direct_reactions", "") or "").strip()
        shared_pathways = str(ev.get("shared_pathways", "") or "").strip()

        if direct_reactions:
            direct_supporters.add(supporter)
        if shared_pathways:
            pathway_supporters.add(supporter)

    direct_n = len(direct_supporters)
    pathway_n = len(pathway_supporters)

    if direct_n >= 2:
        anchor_class = "multiple direct anchors"
        anchor_rank = 1
        reason = (
            f"{direct_n} detected compounds are connected to the candidate by "
            "direct curated biosynthetic reactions."
        )
    elif direct_n == 1:
        anchor_class = "single direct anchor"
        anchor_rank = 2
        reason = (
            "Exactly one detected compound is connected to the candidate by a "
            "direct curated biosynthetic reaction."
        )
    else:
        anchor_class = "no direct anchor"
        anchor_rank = 3
        reason = (
            "No detected compound is connected to the candidate by a direct "
            "curated biosynthetic reaction."
        )

    return {
        "direct_anchor_class": anchor_class,
        "direct_anchor_rank": anchor_rank,
        "direct_anchor_reason": reason,
        "direct_partner_count": direct_n,
        "direct_partners": " | ".join(sorted(direct_supporters)),
        "shared_pathway_partner_count": pathway_n,
        "shared_pathway_partners": " | ".join(sorted(pathway_supporters)),
        "module_size_for_context": int(safe_float(row.get("module_size", 0), 0)),
        "module_pathway_coverage_for_context": safe_float(
            row.get("module_pathway_coverage", 0.0), 0.0
        ),
        "module_mean_network_coverage_for_context": safe_float(
            row.get("module_mean_network_coverage", 0.0), 0.0
        ),
        "module_context_coherence_for_context": safe_float(
            row.get("module_context_coherence", 0.0), 0.0
        ),
    }


def classify_experimental_support_topology(

    row: pd.Series | dict[str, Any],
) -> dict[str, Any]:
    """
    Classify HOW the experimental biosynthetic support is organized.

    Diagnostic only. This does not alter Engine scores, thresholds, modules,
    ambiguity flags, or experimental states.

    Precedence:
      1. direct local support
         At least one detected compound is connected by a direct curated
         reaction to the candidate.

      2. pathway/module support
         No direct detected reaction partner is present, but the candidate is
         supported by shared curated pathway membership / a coherent local
         biosynthetic module.

      3. distant network support
         No direct detected reaction partner and no sufficiently strong shared
         pathway signal; support depends mainly on curated network proximity
         (typically distance 2-3).

      4. no curated module support
         No meaningful curated module was recovered.
    """
    module_size = int(safe_float(row.get("module_size", 0), 0))
    reaction_score = safe_float(
        row.get("module_curated_reaction_support", 0.0), 0.0
    )
    pathway_score = safe_float(row.get("module_pathway_score", 0.0), 0.0)
    network_score = safe_float(
        row.get("module_nearest_network_score", 0.0), 0.0
    )
    direct_cov = safe_float(
        row.get("module_direct_reaction_coverage", 0.0), 0.0
    )
    pathway_cov = safe_float(
        row.get("module_pathway_coverage", 0.0), 0.0
    )
    mean_network_cov = safe_float(
        row.get("module_mean_network_coverage", 0.0), 0.0
    )

    evidence = []
    raw = row.get("module_evidence_json", "[]")
    try:
        parsed = json.loads(str(raw or "[]"))
        if isinstance(parsed, list):
            evidence = [x for x in parsed if isinstance(x, dict)]
    except Exception:
        evidence = []

    direct_supporters = []
    pathway_supporters = []
    distance_1 = []
    distance_2 = []
    distance_3 = []

    for ev in evidence:
        supporter = str(
            ev.get("supporting_compound_name", "")
            or ev.get("supporting_compound_id", "")
        ).strip()
        direct_reactions = str(ev.get("direct_reactions", "") or "").strip()
        shared_pathways = str(ev.get("shared_pathways", "") or "").strip()

        try:
            distance = int(float(ev.get("network_distance", 0)))
        except Exception:
            distance = 0

        if direct_reactions:
            direct_supporters.append(supporter)
        if shared_pathways:
            pathway_supporters.append(supporter)

        if distance == 1:
            distance_1.append(supporter)
        elif distance == 2:
            distance_2.append(supporter)
        elif distance == 3:
            distance_3.append(supporter)

    # Prefer explicit human-readable edge evidence when available; fall back
    # to the coverage metrics generated by Module Context.
    has_direct = bool(direct_supporters) or direct_cov > 0
    has_pathway = bool(pathway_supporters) or pathway_cov > 0

    if module_size <= 0:
        support_type = "no curated module support"
        support_rank = 4
        interpretation = (
            "No detected compound was recovered in a candidate-specific curated "
            "biosynthetic module."
        )

    elif has_direct:
        support_type = "direct local support"
        support_rank = 1
        interpretation = (
            "At least one other detected compound is connected to this candidate "
            "by a direct curated biosynthetic reaction. This is the strongest "
            "topological form of experimental module support."
        )

    elif has_pathway:
        support_type = "pathway/module support"
        support_rank = 2
        interpretation = (
            "No direct detected reaction partner is present, but the candidate "
            "shares curated pathway/module context with other detected compounds."
        )

    elif (
        distance_2
        or distance_3
        or network_score >= 0.60
        or mean_network_cov > 0
    ):
        support_type = "distant network support"
        support_rank = 3
        interpretation = (
            "Support is mainly provided by curated network proximity rather than "
            "a direct detected reaction partner or strong shared-pathway evidence."
        )

    else:
        support_type = "no curated module support"
        support_rank = 4
        interpretation = (
            "A module record exists, but no meaningful direct, shared-pathway, "
            "or distance-2/3 curated support could be established."
        )

    return {
        "support_topology": support_type,
        "support_topology_rank": support_rank,
        "support_topology_interpretation": interpretation,
        "direct_detected_support_count": len(set(x for x in direct_supporters if x)),
        "direct_detected_supporters": " | ".join(sorted(set(x for x in direct_supporters if x))),
        "shared_pathway_support_count": len(set(x for x in pathway_supporters if x)),
        "shared_pathway_supporters": " | ".join(sorted(set(x for x in pathway_supporters if x))),
        "distance1_support_count": len(set(x for x in distance_1 if x)),
        "distance2_support_count": len(set(x for x in distance_2 if x)),
        "distance3_support_count": len(set(x for x in distance_3 if x)),
        "distance2_supporters": " | ".join(sorted(set(x for x in distance_2 if x))),
        "distance3_supporters": " | ".join(sorted(set(x for x in distance_3 if x))),
        "module_direct_reaction_coverage": direct_cov,
        "module_pathway_coverage": pathway_cov,
        "module_mean_network_coverage": mean_network_cov,
        "module_reaction_score_for_topology": reaction_score,
        "module_pathway_score_for_topology": pathway_score,
        "module_network_score_for_topology": network_score,
    }


def experimental_validation_audit(
    results: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any], pd.DataFrame]:
    """
    Audit the experimental validation set without changing Engine v3.1.

    The manually assigned expected state is treated as a validation hypothesis,
    not as biological ground truth.

    Outputs
    -------
    audit:
        One row per evaluable compound with a diagnosis of the relationship
        between expected and calculated states.
    confusion:
        Expected-state × calculated-state count matrix.
    summary:
        Counts by audit diagnosis and basic agreement metrics.
    validation_v2:
        Audited draft validation set. It:
          - preserves agreement cases;
          - proposes label revision only for strong likely expected-state issues;
          - preserves challenge cases for threshold/Engine investigation;
          - excludes negative controls whose own coherent biosynthetic module
            makes them unsuitable as clean negatives.
    """
    if results is None or results.empty:
        return pd.DataFrame(), pd.DataFrame(), {}, pd.DataFrame()

    df = results.copy()

    def text_series(col: str) -> pd.Series:
        if col not in df.columns:
            return pd.Series("", index=df.index, dtype="string")
        return df[col].fillna("").astype(str).str.strip()

    def num_series(col: str) -> pd.Series:
        if col not in df.columns:
            return pd.Series(0.0, index=df.index, dtype=float)
        return pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    expected = text_series("study_expected_state")
    observed = text_series("experimental_status")
    role = text_series("study_validation_role")
    rationale = text_series("study_expected_rationale")

    module_score = num_series("module_biosynthetic_plausibility")
    module_context = num_series("module_context_coherence")
    module_size = num_series("module_size")
    reaction = num_series("module_curated_reaction_support")
    pathway = num_series("module_pathway_score")
    network = num_series("module_nearest_network_score")
    structure = num_series("module_structural_context_score")

    ambiguity = (
        df.get("ambiguity_flag", pd.Series(False, index=df.index))
        .fillna(False)
        .astype(bool)
    )

    evaluable = expected.ne("")
    agreement = evaluable & expected.eq(observed)

    rows: list[dict[str, Any]] = []

    for idx in df.index[evaluable]:
        exp = expected.at[idx]
        obs = observed.at[idx]
        role_value = role.at[idx]
        role_key = role_value.casefold()

        ms = float(module_score.at[idx])
        mc = float(module_context.at[idx])
        msize = int(module_size.at[idx])
        rxn = float(reaction.at[idx])
        pwy = float(pathway.at[idx])
        net = float(network.at[idx])
        struct = float(structure.at[idx])
        amb = bool(ambiguity.at[idx])

        strong_threeway_curated = bool(
            rxn >= 0.90
            and pwy >= 0.89
            and net >= 0.90
        )
        meaningful_curated_module = bool(
            msize > 0
            and (
                rxn >= 0.65
                or pwy >= 0.70
                or net >= 0.80
            )
        )
        broad_coherent_module = bool(
            msize >= 3
            and pwy >= 0.70
            and net >= 0.80
        )

        diagnosis = ""
        confidence = ""
        reason = ""
        recommended_action = ""
        proposed_expected = exp
        include_v2 = True

        if exp == obs:
            diagnosis = "Agreement"
            confidence = "high"
            reason = (
                "The calculated biosynthetic state agrees with the pre-defined "
                "validation expectation."
            )
            recommended_action = "Retain validation label."
            proposed_expected = exp

        elif (
            exp == "Biosynthetically supported"
            and obs == "Plausible"
            and ms >= 0.70
            and strong_threeway_curated
            and not amb
            and mc < 0.55
        ):
            diagnosis = "Likely interpretation/threshold issue"
            confidence = "high"
            reason = (
                "Reaction, pathway, and curated-network evidence are all very "
                "strong, while the call remains Plausible primarily because "
                "module-context coherence is below the provisional Supported "
                "boundary. Do not change the Engine yet."
            )
            recommended_action = (
                "Retain the expected label in validation v2 and revisit the "
                "Supported/Plausible interpretation rule only after the full audit."
            )
            proposed_expected = exp

        elif (
            exp == "Plausible"
            and obs == "Biosynthetically supported"
            and ms >= 0.70
            and strong_threeway_curated
            and mc >= 0.55
            and msize >= 2
            and not amb
        ):
            diagnosis = "Likely expected-state issue"
            confidence = "high"
            reason = (
                "The observed module contains broad curated support and satisfies "
                "the current Supported rule. The manually assigned Plausible "
                "expectation appears conservative."
            )
            recommended_action = (
                "Propose revising the validation expectation to the calculated state."
            )
            proposed_expected = obs

        elif (
            exp == "Ambiguous"
            and obs == "Plausible"
            and msize >= 3
            and rxn >= 0.90
            and pwy >= 0.79
            and net >= 0.80
            and not amb
        ):
            diagnosis = "Likely expected-state issue"
            confidence = "high"
            reason = (
                "The compound has a multi-member module with strong curated "
                "reaction/network support and the Engine does not detect conflicting "
                "evidence. The manually assigned Ambiguous expectation may be too "
                "conservative."
            )
            recommended_action = (
                "Propose revising the validation expectation to Plausible."
            )
            proposed_expected = obs

        elif (
            "negative control" in role_key
            and obs != "Biosynthetically unsupported / suspicious"
            and meaningful_curated_module
        ):
            diagnosis = "Negative-control design issue"
            confidence = "high" if broad_coherent_module else "moderate"
            reason = (
                "This compound was designated as a negative control, but the "
                "current multi-route Module Context model recovers curated "
                "biosynthetic support for it. Being outside the original focal "
                "pathway is not sufficient to define a clean negative control."
            )
            recommended_action = (
                "Exclude this compound from validation v2 as a clean negative "
                "until the negative-control design is revised or independently "
                "justified."
            )
            proposed_expected = exp
            include_v2 = False

        else:
            diagnosis = "Potential Engine failure"
            confidence = "moderate"
            reason = (
                "The expected and calculated states disagree and the discrepancy "
                "is not adequately explained by the predefined audit rules. This "
                "case should be reviewed individually before any threshold tuning."
            )
            recommended_action = (
                "Retain as a challenge case in validation v2 and inspect its "
                "curated module evidence before changing the Engine."
            )
            proposed_expected = exp

        # Explain the component that currently limits Supported calls.
        components = {
            "curated reaction": rxn,
            "pathway": pwy,
            "nearest network": net,
            "module context": mc,
        }
        limiting = min(components, key=components.get)
        strongest = max({**components, "structure": struct},
                        key={**components, "structure": struct}.get)

        topology = classify_experimental_support_topology(df.loc[idx])
        direct_anchor = classify_direct_anchor_evidence(df.loc[idx])

        rows.append(
            {
                "record_id": str(df.at[idx, "record_id"]) if "record_id" in df.columns else "",
                "name": str(df.at[idx, "name"]) if "name" in df.columns else "",
                "validation_role": role_value,
                "expected_state_v1": exp,
                "calculated_state": obs,
                "exact_agreement": bool(exp == obs),
                "audit_diagnosis": diagnosis,
                "audit_confidence": confidence,
                "audit_reason": reason,
                "recommended_action": recommended_action,
                "include_in_validation_v2": bool(include_v2),
                "proposed_expected_state_v2": proposed_expected,
                "module_biosynthetic_plausibility": ms,
                "module_context_coherence": mc,
                "module_size": msize,
                "curated_reaction_support": rxn,
                "pathway_score": pwy,
                "nearest_network_score": net,
                "structural_context_score": struct,
                "ambiguity_flag": amb,
                "strong_threeway_curated_support": strong_threeway_curated,
                "broad_coherent_module": broad_coherent_module,
                "strongest_evidence": strongest,
                "limiting_biosynthetic_evidence": limiting,
                "support_topology": topology["support_topology"],
                "support_topology_rank": topology["support_topology_rank"],
                "support_topology_interpretation": topology["support_topology_interpretation"],
                "direct_detected_support_count": topology["direct_detected_support_count"],
                "direct_detected_supporters": topology["direct_detected_supporters"],
                "shared_pathway_support_count": topology["shared_pathway_support_count"],
                "shared_pathway_supporters": topology["shared_pathway_supporters"],
                "distance1_support_count": topology["distance1_support_count"],
                "distance2_support_count": topology["distance2_support_count"],
                "distance3_support_count": topology["distance3_support_count"],
                "distance2_supporters": topology["distance2_supporters"],
                "distance3_supporters": topology["distance3_supporters"],
                "direct_anchor_class": direct_anchor["direct_anchor_class"],
                "direct_anchor_rank": direct_anchor["direct_anchor_rank"],
                "direct_anchor_reason": direct_anchor["direct_anchor_reason"],
                "direct_partner_count": direct_anchor["direct_partner_count"],
                "direct_partners": direct_anchor["direct_partners"],
                "shared_pathway_partner_count": direct_anchor["shared_pathway_partner_count"],
                "shared_pathway_partners": direct_anchor["shared_pathway_partners"],
                "module_size_for_context": direct_anchor["module_size_for_context"],
                "module_pathway_coverage_for_context": direct_anchor[
                    "module_pathway_coverage_for_context"
                ],
                "module_mean_network_coverage_for_context": direct_anchor[
                    "module_mean_network_coverage_for_context"
                ],
                "module_context_coherence_for_context": direct_anchor[
                    "module_context_coherence_for_context"
                ],
                "original_expected_rationale": rationale.at[idx],
            }
        )

    audit = pd.DataFrame(rows)
    if audit.empty:
        return audit, pd.DataFrame(), {}, pd.DataFrame()

    diagnosis_order = {
        "Potential Engine failure": 1,
        "Likely interpretation/threshold issue": 2,
        "Negative-control design issue": 3,
        "Likely expected-state issue": 4,
        "Agreement": 5,
    }
    audit["audit_priority"] = (
        audit["audit_diagnosis"].map(diagnosis_order).fillna(99).astype(int)
    )
    audit = audit.sort_values(
        ["audit_priority", "module_biosynthetic_plausibility", "name"],
        ascending=[True, True, True],
    ).reset_index(drop=True)

    confusion = pd.crosstab(
        audit["expected_state_v1"],
        audit["calculated_state"],
        dropna=False,
    )
    confusion.index.name = "expected_state"
    confusion = confusion.reset_index()

    summary = {
        "evaluable_compounds": int(len(audit)),
        "exact_agreement_count": int(audit["exact_agreement"].sum()),
        "exact_agreement_fraction": float(audit["exact_agreement"].mean()),
        "agreement": int(audit["audit_diagnosis"].eq("Agreement").sum()),
        "likely_threshold_interpretation_issue": int(
            audit["audit_diagnosis"]
            .eq("Likely interpretation/threshold issue")
            .sum()
        ),
        "likely_expected_state_issue": int(
            audit["audit_diagnosis"]
            .eq("Likely expected-state issue")
            .sum()
        ),
        "negative_control_design_issue": int(
            audit["audit_diagnosis"]
            .eq("Negative-control design issue")
            .sum()
        ),
        "potential_engine_failure": int(
            audit["audit_diagnosis"]
            .eq("Potential Engine failure")
            .sum()
        ),
        "validation_v2_included": int(
            audit["include_in_validation_v2"].sum()
        ),
        "validation_v2_excluded_negative_controls": int(
            (~audit["include_in_validation_v2"]).sum()
        ),
        "proposed_expected_state_changes": int(
            (
                audit["include_in_validation_v2"]
                & audit["proposed_expected_state_v2"].ne(
                    audit["expected_state_v1"]
                )
            ).sum()
        ),
        "direct_local_support": int(
            audit["support_topology"].eq("direct local support").sum()
        ),
        "pathway_module_support": int(
            audit["support_topology"].eq("pathway/module support").sum()
        ),
        "distant_network_support": int(
            audit["support_topology"].eq("distant network support").sum()
        ),
        "no_curated_module_support": int(
            audit["support_topology"].eq("no curated module support").sum()
        ),
        "multiple_direct_anchors": int(
            audit["direct_anchor_class"].eq("multiple direct anchors").sum()
        ),
        "single_direct_anchor": int(
            audit["direct_anchor_class"].eq("single direct anchor").sum()
        ),
        "no_direct_anchor": int(
            audit["direct_anchor_class"].eq("no direct anchor").sum()
        ),
    }

    # ---------------------------------------------------------
    # Draft validation set v2
    # ---------------------------------------------------------
    base_cols = [
        c for c in [
            "record_id",
            "name",
            "inchikey",
            "lotus_id",
            "smiles",
            "match_method",
            "study_validation_role",
            "study_expected_state",
            "study_expected_rationale",
        ]
        if c in df.columns
    ]
    base = df[base_cols].copy()

    validation_v2 = base.merge(
        audit[
            [
                "record_id",
                "expected_state_v1",
                "calculated_state",
                "audit_diagnosis",
                "audit_confidence",
                "audit_reason",
                "recommended_action",
                "include_in_validation_v2",
                "proposed_expected_state_v2",
                "support_topology",
                "support_topology_interpretation",
                "direct_detected_support_count",
                "direct_detected_supporters",
                "shared_pathway_support_count",
                "shared_pathway_supporters",
                "distance2_support_count",
                "distance3_support_count",
                "direct_anchor_class",
                "direct_anchor_reason",
                "direct_partner_count",
                "direct_partners",
                "shared_pathway_partner_count",
                "shared_pathway_partners",
            ]
        ],
        on="record_id",
        how="left",
    )

    validation_v2["validation_set_version"] = "v2_draft_audited"
    validation_v2["label_policy"] = (
        "Expected labels are validation hypotheses, not ground truth. "
        "Engine scores and thresholds were not tuned to produce this draft."
    )
    validation_v2["label_changed_from_v1"] = (
        validation_v2["proposed_expected_state_v2"]
        .fillna("")
        .astype(str)
        .ne(validation_v2["expected_state_v1"].fillna("").astype(str))
        & validation_v2["include_in_validation_v2"].fillna(False).astype(bool)
    )

    preferred_v2 = [
        "validation_set_version",
        "record_id",
        "name",
        "inchikey",
        "lotus_id",
        "smiles",
        "study_validation_role",
        "expected_state_v1",
        "proposed_expected_state_v2",
        "calculated_state",
        "support_topology",
        "support_topology_interpretation",
        "direct_detected_support_count",
        "direct_detected_supporters",
        "shared_pathway_support_count",
        "shared_pathway_supporters",
        "distance2_support_count",
        "distance3_support_count",
        "direct_anchor_class",
        "direct_anchor_reason",
        "direct_partner_count",
        "direct_partners",
        "shared_pathway_partner_count",
        "shared_pathway_partners",
        "label_changed_from_v1",
        "include_in_validation_v2",
        "audit_diagnosis",
        "audit_confidence",
        "audit_reason",
        "recommended_action",
        "study_expected_rationale",
        "match_method",
        "label_policy",
    ]
    validation_v2 = validation_v2[
        [c for c in preferred_v2 if c in validation_v2.columns]
        + [c for c in validation_v2.columns if c not in preferred_v2]
    ]

    return audit, confusion, summary, validation_v2



def build_validation_set_v2_final_review(
    audit: pd.DataFrame,
    validation_v2_draft: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Build the final-review table for validation set v2.

    Audit-only: this function does not modify Engine scores, thresholds, modules,
    ambiguity logic, or experimental_status.

    Two explicit expert-review decisions are frozen here:
      - (-)-epicatechin: expected v2 -> Plausible
      - a coumarin: expected v2 -> Plausible

    trans-resveratrol remains a challenge case with its v1 expectation retained.
    """
    if audit is None or audit.empty:
        return pd.DataFrame(), {}

    def _review_name_key(value: Any) -> str:
        """Minimal normalization used only for expert-review compound labels."""
        s = str(value or "").strip().lower()
        s = s.replace("β", "beta").replace("α", "alpha")
        s = re.sub(r"[^a-z0-9]+", "", s)
        return s

    review = audit.copy()

    # Start conservatively from the audited v2 proposal.
    review["proposed_expected_state_v2_final"] = (
        review["proposed_expected_state_v2"].fillna(review["expected_state_v1"])
    )
    review["v2_review_status"] = "Retain audited proposal"
    review["v2_final_rationale"] = review["audit_reason"].fillna("").astype(str)
    review["v2_challenge_case"] = False

    # Normalize names only for robust expert-review matching.
    normalized_names = review["name"].fillna("").astype(str).map(
        _review_name_key
    )

    epicatechin_keys = {
        _review_name_key("(-)-epicatechin"),
        _review_name_key("epicatechin"),
    }
    coumarin_keys = {
        _review_name_key("a coumarin"),
    }
    resveratrol_keys = {
        _review_name_key("trans-resveratrol"),
        _review_name_key("resveratrol"),
    }

    ep_mask = normalized_names.isin(epicatechin_keys)
    coum_mask = normalized_names.isin(coumarin_keys)
    resv_mask = normalized_names.isin(resveratrol_keys)

    review.loc[ep_mask, "proposed_expected_state_v2_final"] = "Plausible"
    review.loc[ep_mask, "v2_review_status"] = "Expert-reviewed label revision"
    review.loc[ep_mask, "v2_final_rationale"] = (
        "Expected v2 revised from Biosynthetically supported to Plausible. "
        "No direct detected biosynthetic anchor is present; support is recovered "
        "through pathway/module context. This case should not be used to force "
        "the Engine to produce Supported."
    )

    review.loc[coum_mask, "proposed_expected_state_v2_final"] = "Plausible"
    review.loc[coum_mask, "v2_review_status"] = "Expert-reviewed label revision"
    review.loc[coum_mask, "v2_final_rationale"] = (
        "Expected v2 revised from Biosynthetically supported to Plausible. "
        "The annotation is chemically underspecified ('a coumarin') and lacks a "
        "direct detected biosynthetic anchor; support is pathway/module-level."
    )

    review.loc[resv_mask, "v2_review_status"] = "Challenge case — frozen as Plausible"
    review.loc[resv_mask, "v2_challenge_case"] = True
    review.loc[resv_mask, "proposed_expected_state_v2_final"] = review.loc[
        resv_mask, "expected_state_v1"
    ]
    review.loc[resv_mask, "v2_final_rationale"] = (
        "Retain as a challenge case. The curated route is represented through "
        "more distant network/pathway context, but no direct detected reaction "
        "partner is present. Keep the original expectation to test whether the "
        "future Supported/Plausible rule can justify strong route-level support "
        "without an immediate detected precursor/product."
    )

    review["v2_label_changed_from_v1"] = (
        review["proposed_expected_state_v2_final"]
        .fillna("")
        .astype(str)
        .ne(review["expected_state_v1"].fillna("").astype(str))
    )

    # A compact final-review view in the requested order.
    preferred = [
        "record_id",
        "name",
        "expected_state_v1",
        "calculated_state",
        "direct_anchor_class",
        "direct_partner_count",
        "direct_partners",
        "audit_diagnosis",
        "proposed_expected_state_v2_final",
        "v2_label_changed_from_v1",
        "v2_challenge_case",
        "v2_review_status",
        "v2_final_rationale",
        "support_topology",
        "shared_pathway_partner_count",
        "shared_pathway_partners",
        "module_size",
        "module_biosynthetic_plausibility",
        "module_context_coherence",
        "ambiguity_flag",
        "include_in_validation_v2",
        "original_expected_rationale",
    ]
    review = review[
        [c for c in preferred if c in review.columns]
        + [c for c in review.columns if c not in preferred]
    ]


    # ----------------------------------------------------
    # Validation Set v2 semantic freeze
    # ----------------------------------------------------
    # Final category semantics after prospective testing of the hierarchical rule:
    # - Supported: multiple direct curated anchors, no relevant ambiguity.
    # - Plausible: meaningful support based on a single direct anchor,
    #   pathway/module context, or distant network support.
    # - Ambiguous: meaningful but conflicting/non-specific support.
    # - Unsupported/suspicious: no meaningful curated support.
    review_name_key = review["name"].fillna("").astype(str).map(_review_name_key)

    semantic_plausible_names = {
        _review_name_key("naringenin"),
        _review_name_key("ferulate"),
        _review_name_key("umbelliferone"),
        _review_name_key("trans-resveratrol"),
    }
    semantic_mask = review_name_key.isin(semantic_plausible_names)
    review.loc[
        semantic_mask,
        "proposed_expected_state_v2_final",
    ] = "Plausible"

    # Preserve provenance of the conceptual challenge case.
    trans_resveratrol_key = _review_name_key("trans-resveratrol")
    resveratrol_mask = review_name_key.eq(trans_resveratrol_key)

    if "v2_challenge_case" not in review.columns:
        review["v2_challenge_case"] = False
    review["v2_challenge_case"] = review["v2_challenge_case"].fillna(False).astype(bool)
    review.loc[resveratrol_mask, "v2_challenge_case"] = True

    review["v2_challenge_case_note"] = ""
    review.loc[
        resveratrol_mask,
        "v2_challenge_case_note",
    ] = (
        "Conceptual boundary case used to test whether coherent pathway/network "
        "support without any direct detected anchor should qualify as Supported. "
        "The frozen Validation Set v2 classifies this case as Plausible."
    )

    # Explicit provenance for the four semantic-label updates.
    if "v2_review_status" not in review.columns:
        review["v2_review_status"] = ""
    if "v2_final_rationale" not in review.columns:
        review["v2_final_rationale"] = ""

    semantic_rationales = {
        _review_name_key("naringenin"): (
            "Single direct curated anchor plus pathway/module reinforcement. "
            "Under the frozen category semantics, this is Plausible rather than Supported."
        ),
        _review_name_key("ferulate"): (
            "Single direct curated anchor plus pathway/module reinforcement. "
            "Under the frozen category semantics, this is Plausible rather than Supported."
        ),
        _review_name_key("umbelliferone"): (
            "Single direct curated anchor plus pathway/module reinforcement. "
            "Under the frozen category semantics, this is Plausible rather than Supported."
        ),
        _review_name_key("trans-resveratrol"): (
            "No direct detected anchor; support is pathway/network based. "
            "This challenge case defines the Supported→Plausible boundary."
        ),
    }
    for idx in review.index[semantic_mask]:
        key = _review_name_key(review.at[idx, "name"])
        review.at[idx, "v2_review_status"] = "Semantic freeze — hierarchical categories"
        review.at[idx, "v2_final_rationale"] = semantic_rationales.get(
            key,
            str(review.at[idx, "v2_final_rationale"] or ""),
        )

    # Recalculate whether the final v2 label changed from v1, if v1 is present.
    if "expected_state_v1" in review.columns:
        review["v2_label_changed_from_v1"] = (
            review["expected_state_v1"].fillna("").astype(str)
            != review["proposed_expected_state_v2_final"].fillna("").astype(str)
        )

    summary = {
        "reviewed_compounds": int(len(review)),
        "final_v2_included": int(
            review.get(
                "include_in_validation_v2",
                pd.Series(True, index=review.index),
            ).fillna(False).astype(bool).sum()
        ),
        "final_v2_label_changes": int(review["v2_label_changed_from_v1"].sum()),
        "challenge_cases": int(review["v2_challenge_case"].sum()),
        "expert_reviewed_label_revisions": int(
            review["v2_review_status"]
            .eq("Expert-reviewed label revision")
            .sum()
        ),
    }

    return review, summary


def _binary_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """ROC AUC from pairwise positive-vs-negative comparisons; no sklearn dependency."""
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    wins = 0.0
    total = float(len(pos) * len(neg))
    for pscore in pos:
        wins += float(np.sum(pscore > neg))
        wins += 0.5 * float(np.sum(np.isclose(pscore, neg)))
    return wins / total


def _average_precision(labels: np.ndarray, scores: np.ndarray) -> float:
    """Average precision for binary labels; no sklearn dependency."""
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    positives = int(labels.sum())
    if positives == 0:
        return float("nan")
    order = np.argsort(scores)[::-1]
    ranked = labels[order]
    cumulative = np.cumsum(ranked)
    precision = cumulative / (np.arange(len(ranked)) + 1)
    return float(np.sum(precision * ranked) / positives)


def _v3_candidate_context_score(
    candidate_id: str,
    context_ids: list[str],
    chemistry: pd.DataFrame,
    fingerprints: list[Any],
    resolved_edges: pd.DataFrame,
    id_to_pos: dict[str, int],
) -> dict[str, Any]:
    """
    Score one proposed annotation against a complete observed context.

    Returns both:
      - v3_score: frozen/local-context Engine v3 score
      - v31_score: optimized Engine v3.1 Global Context Coherence score

    class/superclass/TYPES remain descriptive only.
    """
    candidate_id = str(candidate_id)
    context_set = {str(x) for x in context_ids if str(x) != candidate_id}
    context_size = max(len(context_set), 1)

    working = resolved_edges.copy()
    working["atlas_source_id"] = (
        working["atlas_source_id"].fillna("").astype(str)
    )
    working["atlas_target_id"] = (
        working["atlas_target_id"].fillna("").astype(str)
    )
    working["pathway"] = working.get(
        "pathway", pd.Series("", index=working.index)
    ).fillna("").astype(str)

    touching = working.loc[
        working["atlas_source_id"].eq(candidate_id)
        | working["atlas_target_id"].eq(candidate_id)
    ]

    direct_context_ids: set[str] = set()
    direct_reactions: set[str] = set()
    direct_enzymes: set[str] = set()

    for _, edge in touching.iterrows():
        src = str(edge.get("atlas_source_id", ""))
        tgt = str(edge.get("atlas_target_id", ""))
        other = tgt if src == candidate_id else src
        if other in context_set:
            direct_context_ids.add(other)
            reaction = str(edge.get("reaction", "")).strip()
            enzyme = str(edge.get("enzyme", "")).strip()
            if reaction:
                direct_reactions.add(reaction)
            if enzyme:
                direct_enzymes.add(enzyme)

    if direct_context_ids:
        reaction_score = 1.0
    elif len(touching):
        reaction_score = 0.65
    else:
        reaction_score = 0.0

    # --------------------------------------------------------
    # Pathway membership
    # --------------------------------------------------------
    memberships: dict[str, set[str]] = defaultdict(set)
    graph = nx.Graph()

    for _, edge in working.iterrows():
        src = str(edge.get("atlas_source_id", "")).strip()
        tgt = str(edge.get("atlas_target_id", "")).strip()
        pathway = str(edge.get("pathway", "")).strip()

        if src and tgt:
            graph.add_edge(src, tgt)

        if pathway:
            if src:
                memberships[src].add(pathway)
            if tgt:
                memberships[tgt].add(pathway)

    candidate_pathways = memberships.get(candidate_id, set())
    shared_pathways: set[str] = set()
    sharing_context: set[str] = set()

    for other in context_set:
        shared = candidate_pathways & memberships.get(other, set())
        if shared:
            shared_pathways.update(shared)
            sharing_context.add(other)

    if sharing_context:
        pathway_score = min(
            1.0,
            0.70 + 0.10 * min(len(sharing_context), 3),
        )
    elif candidate_pathways:
        pathway_score = 0.35
    else:
        pathway_score = 0.0

    # --------------------------------------------------------
    # Network distances to ALL observed context compounds
    # --------------------------------------------------------
    shortest = None
    nearest_network_id = ""
    distance_by_context: dict[str, int] = {}
    network_support_values: list[float] = []

    if candidate_id in graph:
        for other in context_set:
            if other not in graph:
                network_support_values.append(0.0)
                continue

            try:
                distance = int(
                    nx.shortest_path_length(
                        graph,
                        candidate_id,
                        other,
                    )
                )
            except nx.NetworkXNoPath:
                network_support_values.append(0.0)
                continue

            distance_by_context[other] = distance

            if shortest is None or distance < shortest:
                shortest = distance
                nearest_network_id = other

            if distance == 1:
                support = 1.0
            elif distance == 2:
                support = 0.80
            elif distance == 3:
                support = 0.60
            elif distance <= 5:
                support = 0.35
            else:
                support = 0.15

            network_support_values.append(support)

    if shortest is None:
        network_score = 0.0
    elif shortest == 1:
        network_score = 1.0
    elif shortest == 2:
        network_score = 0.80
    elif shortest == 3:
        network_score = 0.60
    elif shortest <= 5:
        network_score = 0.35
    else:
        network_score = 0.15

    # Ensure one value for every context compound.
    if len(network_support_values) < len(context_set):
        network_support_values.extend(
            [0.0] * (len(context_set) - len(network_support_values))
        )

    mean_network_coverage = (
        float(np.mean(network_support_values))
        if network_support_values
        else 0.0
    )

    # --------------------------------------------------------
    # Global context coherence — NEW in v3.1
    # --------------------------------------------------------
    direct_reaction_coverage = len(direct_context_ids) / context_size
    pathway_coverage = len(sharing_context) / context_size

    global_context_coherence = (
        V31_COHERENCE_WEIGHTS["direct_reaction_coverage"]
        * direct_reaction_coverage
        + V31_COHERENCE_WEIGHTS["pathway_coverage"]
        * pathway_coverage
        + V31_COHERENCE_WEIGHTS["network_coverage"]
        * mean_network_coverage
    )

    context_supported_ids = set(direct_context_ids) | set(sharing_context)
    context_supported_ids.update(
        cid
        for cid, dist in distance_by_context.items()
        if dist <= 3
    )
    context_supported_fraction = (
        len(context_supported_ids) / context_size
    )

    # --------------------------------------------------------
    # Structural context: supporting evidence only
    # --------------------------------------------------------
    structural_score = 0.0
    nearest_structural_id = ""

    candidate_pos = id_to_pos.get(candidate_id)
    context_positions = [
        id_to_pos[x]
        for x in context_set
        if x in id_to_pos
    ]

    if candidate_pos is not None and context_positions:
        sims = np.asarray(
            DataStructs.BulkTanimotoSimilarity(
                fingerprints[candidate_pos],
                [fingerprints[x] for x in context_positions],
            ),
            dtype=float,
        )
        if len(sims):
            best = int(np.argmax(sims))
            structural_score = float(sims[best])
            nearest_structural_id = str(
                chemistry.iloc[
                    context_positions[best]
                ].get("record_id", "")
            )

    # Frozen Engine v3 score.
    v3_score = (
        PLAUSIBILITY_WEIGHTS["curated_reaction_support"]
        * reaction_score
        + PLAUSIBILITY_WEIGHTS["co_detected_pathway"]
        * pathway_score
        + PLAUSIBILITY_WEIGHTS["network_context"]
        * network_score
        + PLAUSIBILITY_WEIGHTS["structural_context"]
        * structural_score
    )

    # Optimized Engine v3.1.
    v31_score = (
        V31_WEIGHTS["curated_reaction_support"]
        * reaction_score
        + V31_WEIGHTS["co_detected_pathway"]
        * pathway_score
        + V31_WEIGHTS["network_context"]
        * network_score
        + V31_WEIGHTS["global_context_coherence"]
        * global_context_coherence
        + V31_WEIGHTS["structural_context"]
        * structural_score
    )

    return {
        "v3_score": float(v3_score),
        "v31_score": float(v31_score),
        "reaction_score": float(reaction_score),
        "pathway_score": float(pathway_score),
        "network_score": float(network_score),
        "global_context_coherence": float(global_context_coherence),
        "direct_reaction_coverage": float(direct_reaction_coverage),
        "pathway_coverage": float(pathway_coverage),
        "mean_network_coverage": float(mean_network_coverage),
        "context_supported_fraction": float(
            context_supported_fraction
        ),
        "structural_score": float(structural_score),
        "direct_context_count": len(direct_context_ids),
        "shared_pathway_count": len(shared_pathways),
        "shortest_curated_distance": (
            shortest if shortest is not None else np.nan
        ),
        "nearest_network_id": nearest_network_id,
        "nearest_structural_id": nearest_structural_id,
        "direct_reactions": "|".join(
            sorted(direct_reactions)
        ),
        "direct_enzymes": "|".join(
            sorted(direct_enzymes)
        ),
        "shared_pathways": "|".join(
            sorted(shared_pathways)
        ),
    }



def prioritize_candidate_universe(
    nodes: pd.DataFrame,
    matched: pd.DataFrame,
    chemistry: pd.DataFrame,
    fingerprints: list[Any],
    resolved_edges: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Rank the already-generated dual-portal candidate universe against the
    observed study context.

    Candidate generation remains completely separate from prioritization:

        structural portal UNION biosynthetic portal -> candidate universe
        candidate universe + detected context -> priority ranking

    No holdout identities or expected compounds are used. The ranking reuses
    the frozen Engine v3.1 evidence family (reaction, pathway, curated-network,
    global-context coherence and structural context) without changing its
    weights. Structural evidence is calculated directly from fingerprints for
    every candidate, including biosynthetic-only candidates; therefore a zero
    `similarity_to_hit` from the generation portal is never treated as a
    biological penalty.
    """
    if nodes is None or nodes.empty:
        return nodes, pd.DataFrame()

    out_nodes = nodes.copy()
    candidate_mask = out_nodes.get(
        "role", pd.Series("", index=out_nodes.index)
    ).fillna("").astype(str).eq("candidate")
    candidate_rows = out_nodes.loc[candidate_mask].copy()
    if candidate_rows.empty:
        return out_nodes, pd.DataFrame()

    detected_ids = [
        str(x) for x in matched.get(
            "record_id", pd.Series(dtype=str)
        ).fillna("").astype(str).tolist() if str(x)
    ]
    detected_set = set(detected_ids)
    context_size = max(len(detected_set), 1)

    id_to_pos = {
        str(record_id): int(pos)
        for pos, record_id in enumerate(
            chemistry["record_id"].fillna("").astype(str)
        )
    }
    context_positions = [
        id_to_pos[x] for x in detected_ids if x in id_to_pos
    ]
    context_fps = [fingerprints[x] for x in context_positions]
    context_ids_in_chemistry = [
        str(chemistry.iloc[x].get("record_id", ""))
        for x in context_positions
    ]

    # --------------------------------------------------------
    # Precompute the curated PlantCyc network once.
    # --------------------------------------------------------
    graph = nx.Graph()
    memberships: dict[str, set[str]] = defaultdict(set)
    incident_edges: dict[str, list[dict[str, str]]] = defaultdict(list)

    working = (
        resolved_edges.copy()
        if isinstance(resolved_edges, pd.DataFrame)
        else pd.DataFrame()
    )
    if not working.empty:
        for _, edge in working.iterrows():
            src = str(edge.get("atlas_source_id", "") or "").strip()
            tgt = str(edge.get("atlas_target_id", "") or "").strip()
            if not src or not tgt:
                continue

            pathway = str(edge.get("pathway", "") or "").strip()
            reaction = str(edge.get("reaction", "") or "").strip()
            reaction_id = str(edge.get("reaction_id", "") or "").strip()
            enzyme = str(edge.get("enzyme", "") or "").strip()

            graph.add_edge(src, tgt)
            if pathway:
                memberships[src].add(pathway)
                memberships[tgt].add(pathway)

            payload = {
                "source": src,
                "target": tgt,
                "pathway": pathway,
                "reaction": reaction,
                "reaction_id": reaction_id,
                "enzyme": enzyme,
            }
            incident_edges[src].append(payload)
            incident_edges[tgt].append(payload)

    # Distances are computed from detected compounds once, rather than
    # rebuilding / traversing the graph independently for every candidate.
    distance_from_context: dict[str, dict[str, int]] = {}
    for context_id in detected_ids:
        if context_id in graph:
            distance_from_context[context_id] = dict(
                nx.single_source_shortest_path_length(graph, context_id)
            )
        else:
            distance_from_context[context_id] = {}

    rows: list[dict[str, Any]] = []

    for _, candidate in candidate_rows.iterrows():
        candidate_id = str(candidate.get("record_id", "") or "")
        if not candidate_id:
            continue

        # ----------------------------------------------------
        # Direct curated reaction support
        # ----------------------------------------------------
        direct_context_ids: set[str] = set()
        direct_reactions: set[str] = set()
        direct_reaction_ids: set[str] = set()
        direct_enzymes: set[str] = set()

        touching = incident_edges.get(candidate_id, [])
        for edge in touching:
            other = (
                edge["target"]
                if edge["source"] == candidate_id
                else edge["source"]
            )
            if other in detected_set:
                direct_context_ids.add(other)
                if edge["reaction"]:
                    direct_reactions.add(edge["reaction"])
                if edge["reaction_id"]:
                    direct_reaction_ids.add(edge["reaction_id"])
                if edge["enzyme"]:
                    direct_enzymes.add(edge["enzyme"])

        if direct_context_ids:
            reaction_score = 1.0
        elif touching:
            reaction_score = 0.65
        else:
            reaction_score = 0.0

        # ----------------------------------------------------
        # Curated pathway context
        # ----------------------------------------------------
        candidate_pathways = memberships.get(candidate_id, set())
        shared_pathways: set[str] = set()
        sharing_context: set[str] = set()
        for other in detected_set:
            shared = candidate_pathways & memberships.get(other, set())
            if shared:
                shared_pathways.update(shared)
                sharing_context.add(other)

        if sharing_context:
            pathway_score = min(
                1.0,
                0.70 + 0.10 * min(len(sharing_context), 3),
            )
        elif candidate_pathways:
            pathway_score = 0.35
        else:
            pathway_score = 0.0

        # ----------------------------------------------------
        # Network distance and global-context coherence
        # ----------------------------------------------------
        distance_by_context: dict[str, int] = {}
        network_support_values: list[float] = []
        shortest: int | None = None
        nearest_network_id = ""

        for context_id in detected_ids:
            distance = distance_from_context.get(context_id, {}).get(
                candidate_id
            )
            if distance is None:
                network_support_values.append(0.0)
                continue

            distance = int(distance)
            distance_by_context[context_id] = distance
            if shortest is None or distance < shortest:
                shortest = distance
                nearest_network_id = context_id

            if distance == 1:
                support = 1.0
            elif distance == 2:
                support = 0.80
            elif distance == 3:
                support = 0.60
            elif distance <= 5:
                support = 0.35
            else:
                support = 0.15
            network_support_values.append(support)

        if shortest is None:
            network_score = 0.0
        elif shortest == 1:
            network_score = 1.0
        elif shortest == 2:
            network_score = 0.80
        elif shortest == 3:
            network_score = 0.60
        elif shortest <= 5:
            network_score = 0.35
        else:
            network_score = 0.15

        mean_network_coverage = (
            float(np.mean(network_support_values))
            if network_support_values
            else 0.0
        )
        direct_reaction_coverage = len(direct_context_ids) / context_size
        pathway_coverage = len(sharing_context) / context_size
        global_context_coherence = (
            V31_COHERENCE_WEIGHTS["direct_reaction_coverage"]
            * direct_reaction_coverage
            + V31_COHERENCE_WEIGHTS["pathway_coverage"]
            * pathway_coverage
            + V31_COHERENCE_WEIGHTS["network_coverage"]
            * mean_network_coverage
        )

        context_supported_ids = set(direct_context_ids) | set(sharing_context)
        context_supported_ids.update(
            cid for cid, dist in distance_by_context.items() if dist <= 3
        )
        context_supported_fraction = (
            len(context_supported_ids) / context_size
        )

        # ----------------------------------------------------
        # Structural context -- supporting evidence for ALL
        # candidates, independently of their generation portal.
        # ----------------------------------------------------
        structural_score = 0.0
        nearest_structural_id = ""
        candidate_pos = id_to_pos.get(candidate_id)
        if candidate_pos is not None and context_fps:
            similarities = np.asarray(
                DataStructs.BulkTanimotoSimilarity(
                    fingerprints[candidate_pos], context_fps
                ),
                dtype=float,
            )
            if len(similarities):
                best_idx = int(np.argmax(similarities))
                structural_score = float(similarities[best_idx])
                nearest_structural_id = context_ids_in_chemistry[best_idx]

        v3_score = (
            PLAUSIBILITY_WEIGHTS["curated_reaction_support"]
            * reaction_score
            + PLAUSIBILITY_WEIGHTS["co_detected_pathway"]
            * pathway_score
            + PLAUSIBILITY_WEIGHTS["network_context"]
            * network_score
            + PLAUSIBILITY_WEIGHTS["structural_context"]
            * structural_score
        )
        v31_score = (
            V31_WEIGHTS["curated_reaction_support"]
            * reaction_score
            + V31_WEIGHTS["co_detected_pathway"]
            * pathway_score
            + V31_WEIGHTS["network_context"]
            * network_score
            + V31_WEIGHTS["global_context_coherence"]
            * global_context_coherence
            + V31_WEIGHTS["structural_context"]
            * structural_score
        )

        rows.append(
            {
                "record_id": candidate_id,
                "name": str(candidate.get("label", "") or ""),
                "inchikey": str(candidate.get("inchikey", "") or ""),
                "lotus_id": str(candidate.get("lotus_id", "") or ""),
                "candidate_origin": str(candidate.get("candidate_origin", "") or ""),
                "structural_candidate": bool(candidate.get("structural_candidate", False)),
                "biosynthetic_candidate": bool(candidate.get("biosynthetic_candidate", False)),
                "biosynthetic_depth": int(candidate.get("biosynthetic_depth", 0) or 0),
                "biosynthetic_seed_ids": str(candidate.get("biosynthetic_seed_ids", "") or ""),
                "candidate_priority_score": float(v31_score),
                "candidate_priority_v3_score": float(v3_score),
                "priority_reaction_score": float(reaction_score),
                "priority_pathway_score": float(pathway_score),
                "priority_network_score": float(network_score),
                "priority_global_context_coherence": float(global_context_coherence),
                "priority_structural_score": float(structural_score),
                "priority_direct_detected_anchor_count": int(len(direct_context_ids)),
                "priority_direct_detected_anchor_ids": "|".join(sorted(direct_context_ids)),
                "priority_shared_pathway_count": int(len(shared_pathways)),
                "priority_shared_pathways": "|".join(sorted(shared_pathways)),
                "priority_shortest_curated_distance": (
                    int(shortest) if shortest is not None else np.nan
                ),
                "priority_nearest_network_id": nearest_network_id,
                "priority_nearest_structural_id": nearest_structural_id,
                "priority_direct_reactions": "|".join(sorted(direct_reactions)),
                "priority_direct_reaction_ids": "|".join(sorted(direct_reaction_ids)),
                "priority_direct_enzymes": "|".join(sorted(direct_enzymes)),
                "priority_direct_reaction_coverage": float(direct_reaction_coverage),
                "priority_pathway_coverage": float(pathway_coverage),
                "priority_mean_network_coverage": float(mean_network_coverage),
                "priority_context_supported_fraction": float(context_supported_fraction),
                "candidate_priority_rule": "dual_portal_frozen_v31_context_1",
            }
        )

    ranking = pd.DataFrame(rows)
    if ranking.empty:
        return out_nodes, ranking

    ranking = ranking.sort_values(
        [
            "candidate_priority_score",
            "priority_direct_detected_anchor_count",
            "priority_global_context_coherence",
            "priority_network_score",
            "priority_structural_score",
        ],
        ascending=[False, False, False, False, False],
        kind="mergesort",
    ).reset_index(drop=True)
    ranking["candidate_priority_rank"] = np.arange(1, len(ranking) + 1)
    if len(ranking) == 1:
        ranking["candidate_priority_percentile"] = 1.0
    else:
        ranking["candidate_priority_percentile"] = 1.0 - (
            (ranking["candidate_priority_rank"] - 1) / (len(ranking) - 1)
        )

    # Merge ranking fields back into the node table so Nodes CSV and GraphML
    # carry exactly the same prioritization evidence.
    ranking_fields = [
        c for c in ranking.columns
        if c not in {
            "name", "inchikey", "lotus_id", "candidate_origin",
            "structural_candidate", "biosynthetic_candidate",
            "biosynthetic_depth", "biosynthetic_seed_ids"
        }
    ]
    merge_frame = ranking[ranking_fields].copy()
    out_nodes = out_nodes.merge(
        merge_frame,
        on="record_id",
        how="left",
        validate="one_to_one",
    )
    return out_nodes, ranking


def _benchmark_identity_token(value: Any) -> str:
    """Conservative text token for benchmark identity matching."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return str(value).strip()


def _benchmark_name_token(value: Any) -> str:
    text = _benchmark_identity_token(value).lower()
    if not text:
        return ""
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\\s+", " ", text).strip()


def _prepare_holdout_reference(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize a benchmark holdout table without changing the study/network."""
    if frame is None or frame.empty:
        return pd.DataFrame()
    out = frame.copy()
    out.columns = [clean_column_name(c) for c in out.columns]
    out = merge_duplicate_columns(out)
    # Accept common tier-column names while preserving holdout_tier as the
    # canonical benchmark field. No tier is inferred from the model output.
    if "holdout_tier" not in out.columns:
        for tier_alias in ["tier", "validation_tier", "benchmark_tier", "holdout_group"]:
            if tier_alias in out.columns:
                out["holdout_tier"] = out[tier_alias]
                break
    for col in ["name", "inchikey", "lotus_id", "smiles", "holdout_tier"]:
        if col not in out.columns:
            out[col] = ""
    out["name"] = out["name"].fillna("").astype(str).str.strip()
    out["inchikey"] = out["inchikey"].fillna("").astype(str).str.strip()
    out["lotus_id"] = out["lotus_id"].fillna("").astype(str).str.strip()
    out["smiles"] = out["smiles"].fillna("").astype(str).str.strip()
    out["holdout_tier"] = out["holdout_tier"].fillna("").astype(str).str.strip()
    out["_canonical_smiles"] = out["smiles"].map(canonicalize_smiles_value)
    out["_name_token"] = out["name"].map(_benchmark_name_token)
    out["holdout_index"] = np.arange(1, len(out) + 1)
    return out


def _candidate_identity_frame(
    candidate_prioritization: pd.DataFrame,
    nodes: pd.DataFrame,
) -> pd.DataFrame:
    if candidate_prioritization is None or candidate_prioritization.empty:
        return pd.DataFrame()
    cand = candidate_prioritization.copy()
    node_cols = [
        c for c in ["record_id", "label", "smiles", "inchikey", "lotus_id"]
        if c in nodes.columns
    ]
    if node_cols:
        node_identity = nodes.loc[
            nodes.get("role", pd.Series("", index=nodes.index)).fillna("").astype(str).eq("candidate"),
            node_cols,
        ].copy()
        rename = {}
        if "label" in node_identity.columns:
            rename["label"] = "node_label"
        node_identity = node_identity.rename(columns=rename)
        keep = [c for c in node_identity.columns if c == "record_id" or c not in cand.columns]
        if "record_id" in keep:
            cand = cand.merge(node_identity[keep], on="record_id", how="left")
    if "name" not in cand.columns:
        cand["name"] = cand.get("node_label", "")
    elif "node_label" in cand.columns:
        cand["name"] = cand["name"].where(cand["name"].fillna("").astype(str).str.strip().ne(""), cand["node_label"])
    for col in ["name", "inchikey", "lotus_id", "smiles"]:
        if col not in cand.columns:
            cand[col] = ""
        cand[col] = cand[col].fillna("").astype(str).str.strip()
    cand["_canonical_smiles"] = cand["smiles"].map(canonicalize_smiles_value)
    cand["_name_token"] = cand["name"].map(_benchmark_name_token)
    return cand


def _identity_overlap_details(reference: pd.DataFrame, observed: pd.DataFrame) -> pd.DataFrame:
    """
    Return exact holdout-vs-detected overlaps for leakage control.

    Leakage is intentionally hierarchical and conservative. Strong molecular
    identifiers (InChIKey, LOTUS ID, canonical SMILES) take precedence. A
    normalized-name fallback is used only when the holdout row itself has no
    strong identifier. This prevents annotation labels or source IDs that were
    carried through matching from producing false-positive leakage warnings.
    """
    cols = ["reference_index", "match_method", "matched_value"]
    if reference is None or reference.empty or observed is None or observed.empty:
        return pd.DataFrame(columns=cols)

    obs = observed.copy()
    for col in ["inchikey", "lotus_id", "smiles", "name"]:
        if col not in obs.columns:
            obs[col] = ""
        obs[col] = obs[col].fillna("").astype(str).str.strip()

    obs_ik = {x.upper() for x in obs["inchikey"] if x}
    obs_lotus = {x.upper() for x in obs["lotus_id"] if x}
    obs_smiles = {canonicalize_smiles_value(x) for x in obs["smiles"] if x}
    obs_smiles.discard("")
    obs_names = {_benchmark_name_token(x) for x in obs["name"] if x}
    obs_names.discard("")

    rows = []
    for idx, row in reference.iterrows():
        ik = str(row.get("inchikey", "") or "").strip()
        lotus = str(row.get("lotus_id", "") or "").strip()
        csmiles = str(row.get("_canonical_smiles", "") or "").strip()
        name_token = str(row.get("_name_token", "") or "").strip()

        if ik and ik.upper() in obs_ik:
            rows.append({"reference_index": idx, "match_method": "exact_inchikey", "matched_value": ik})
            continue
        if lotus and lotus.upper() in obs_lotus:
            rows.append({"reference_index": idx, "match_method": "exact_lotus_id", "matched_value": lotus})
            continue
        if csmiles and csmiles in obs_smiles:
            rows.append({"reference_index": idx, "match_method": "canonical_smiles", "matched_value": csmiles})
            continue

        # Name-only leakage is valid only for rows lacking molecular identifiers.
        has_strong_reference_identity = bool(ik or lotus or csmiles)
        if (not has_strong_reference_identity) and name_token and name_token in obs_names:
            rows.append({"reference_index": idx, "match_method": "unique_normalized_name", "matched_value": name_token})

    return pd.DataFrame(rows, columns=cols)


def _identity_overlap_indices(reference: pd.DataFrame, observed: pd.DataFrame) -> list[int]:
    """Backward-compatible helper returning only overlapping reference indices."""
    details = _identity_overlap_details(reference, observed)
    return details["reference_index"].tolist() if not details.empty else []


def prospective_holdout_evaluation(
    holdout_reference: pd.DataFrame,
    candidate_prioritization: pd.DataFrame,
    nodes: pd.DataFrame,
    matched_study: pd.DataFrame,
    recall_ks: tuple[int, ...] = (5, 10, 20, 50, 100, 200),
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """
    Post-hoc benchmark evaluation of hidden compounds against an already-built
    candidate ranking. The holdout file is NEVER used to build, expand, score,
    or rank the Atlas; it is used only after ranking has been completed.
    """
    ref = _prepare_holdout_reference(holdout_reference)
    cand = _candidate_identity_frame(candidate_prioritization, nodes)
    if ref.empty:
        raise ValueError("The holdout reference is empty.")
    if cand.empty:
        raise ValueError("No candidate prioritization is available. Build the Atlas first.")

    # Leakage must be checked against the Atlas nodes actually marked as detected,
    # rather than against annotation labels carried through database matching.
    detected_nodes = pd.DataFrame()
    if nodes is not None and not nodes.empty:
        role_series = nodes.get("role", pd.Series("", index=nodes.index)).fillna("").astype(str).str.lower()
        detected_flag = nodes.get("detected", pd.Series(False, index=nodes.index))
        if not pd.api.types.is_bool_dtype(detected_flag):
            detected_flag = detected_flag.fillna(False).astype(str).str.lower().isin(["true", "1", "yes"])
        detected_mask = role_series.eq("detected") | detected_flag.astype(bool)
        detected_nodes = nodes.loc[detected_mask].copy()
        if "label" in detected_nodes.columns and "name" not in detected_nodes.columns:
            detected_nodes["name"] = detected_nodes["label"]

    leakage_details = _identity_overlap_details(ref, detected_nodes)
    if not leakage_details.empty:
        leaked = ref.loc[
            leakage_details["reference_index"].tolist(),
            ["holdout_index", "name", "inchikey", "lotus_id"],
        ].copy()
        leaked = leaked.merge(
            leakage_details,
            left_index=True,
            right_on="reference_index",
            how="left",
        )
        examples = []
        for _, lr in leaked.head(8).iterrows():
            label = str(lr.get("name", "") or lr.get("inchikey", "") or lr.get("lotus_id", "") or "holdout")
            examples.append(f"{label} [{lr.get('match_method', 'identity match')}]")
        raise ValueError(
            "Holdout leakage detected: one or more reference compounds are already present "
            "among the Atlas nodes marked as detected. Run the Atlas using only the visible/input "
            f"set before evaluating holdouts. Examples: {', '.join(examples)}."
        )

    # Unique candidate lookups. Ambiguous name-only matches are intentionally rejected.
    lookup_cols = {
        "inchikey": {}, "lotus_id": {}, "_canonical_smiles": {}, "_name_token": {}
    }
    for col in lookup_cols:
        groups = defaultdict(list)
        for idx, value in cand[col].items():
            token = _benchmark_identity_token(value)
            if token:
                groups[token].append(idx)
        lookup_cols[col] = {k: v[0] for k, v in groups.items() if len(v) == 1}

    rows = []
    for _, h in ref.iterrows():
        candidate_idx = None
        match_method = ""
        for col, method in [
            ("inchikey", "exact_inchikey"),
            ("lotus_id", "exact_lotus_id"),
            ("_canonical_smiles", "canonical_smiles"),
            ("_name_token", "unique_normalized_name"),
        ]:
            token = _benchmark_identity_token(h[col])
            if token and token in lookup_cols[col]:
                candidate_idx = lookup_cols[col][token]
                match_method = method
                break

        base = {
            "holdout_index": int(h["holdout_index"]),
            "holdout_name": h["name"],
            "holdout_inchikey": h["inchikey"],
            "holdout_lotus_id": h["lotus_id"],
            "holdout_tier": h["holdout_tier"],
            "generated_as_candidate": candidate_idx is not None,
            "holdout_match_method": match_method,
        }
        if candidate_idx is None:
            base.update({
                "candidate_record_id": "",
                "candidate_name": "",
                "candidate_origin": "not_generated",
                "candidate_priority_rank": np.nan,
                "candidate_priority_score": np.nan,
                "candidate_priority_percentile": np.nan,
                "priority_direct_detected_anchor_count": 0,
                "priority_shortest_curated_distance": np.nan,
                "priority_structural_score": np.nan,
                "reciprocal_rank": 0.0,
            })
        else:
            c = cand.loc[candidate_idx]
            rank = float(c.get("candidate_priority_rank", np.nan))
            base.update({
                "candidate_record_id": str(c.get("record_id", "") or ""),
                "candidate_name": str(c.get("name", "") or ""),
                "candidate_origin": str(c.get("candidate_origin", "") or ""),
                "candidate_priority_rank": rank,
                "candidate_priority_score": float(c.get("candidate_priority_score", np.nan)),
                "candidate_priority_percentile": float(c.get("candidate_priority_percentile", np.nan)),
                "priority_direct_detected_anchor_count": int(c.get("priority_direct_detected_anchor_count", 0) or 0),
                "priority_shortest_curated_distance": c.get("priority_shortest_curated_distance", np.nan),
                "priority_structural_score": float(c.get("priority_structural_score", np.nan)),
                "reciprocal_rank": (1.0 / rank) if np.isfinite(rank) and rank > 0 else 0.0,
            })
        for k in recall_ks:
            rank_val = base["candidate_priority_rank"]
            base[f"recovered_at_{k}"] = bool(
                candidate_idx is not None and np.isfinite(rank_val) and rank_val <= k
            )
        rows.append(base)

    detail = pd.DataFrame(rows).sort_values(
        ["generated_as_candidate", "candidate_priority_rank", "holdout_index"],
        ascending=[False, True, True],
        na_position="last",
    ).reset_index(drop=True)

    total = len(detail)
    generated = int(detail["generated_as_candidate"].sum())
    recovered_ranks = detail.loc[detail["generated_as_candidate"], "candidate_priority_rank"].dropna()
    summary_dict: dict[str, Any] = {
        "n_holdouts": total,
        "candidate_universe_size": int(len(cand)),
        "n_generated": generated,
        "candidate_generation_recall": generated / total if total else np.nan,
        "mrr_all_holdouts": float(detail["reciprocal_rank"].mean()) if total else np.nan,
        "median_rank_recovered": float(recovered_ranks.median()) if len(recovered_ranks) else np.nan,
        "mean_rank_recovered": float(recovered_ranks.mean()) if len(recovered_ranks) else np.nan,
    }
    for k in recall_ks:
        summary_dict[f"recall_at_{k}"] = float(detail[f"recovered_at_{k}"].mean()) if total else np.nan
    summary = pd.DataFrame([summary_dict])

    tier_rows = []
    tier_values = [x for x in detail["holdout_tier"].dropna().astype(str).unique() if x]
    for tier in sorted(tier_values):
        block = detail.loc[detail["holdout_tier"].eq(tier)].copy()
        ranks = block.loc[block["generated_as_candidate"], "candidate_priority_rank"].dropna()
        row = {
            "holdout_tier": tier,
            "n_holdouts": len(block),
            "n_generated": int(block["generated_as_candidate"].sum()),
            "candidate_generation_recall": float(block["generated_as_candidate"].mean()),
            "mrr_all_holdouts": float(block["reciprocal_rank"].mean()),
            "median_rank_recovered": float(ranks.median()) if len(ranks) else np.nan,
            "mean_rank_recovered": float(ranks.mean()) if len(ranks) else np.nan,
        }
        for k in recall_ks:
            row[f"recall_at_{k}"] = float(block[f"recovered_at_{k}"].mean())
        tier_rows.append(row)
    tier_summary = pd.DataFrame(tier_rows)

    settings = {
        "evaluation_type": "prospective_holdout_posthoc",
        "holdout_used_for_generation": False,
        "holdout_used_for_candidate_scoring": False,
        "holdout_used_for_ranking": False,
        "identity_matching_priority": "exact InChIKey > exact LOTUS ID > canonical SMILES > unique normalized name",
        "recall_cutoffs": "|".join(str(x) for x in recall_ks),
        "candidate_priority_rule": str(cand.get("candidate_priority_rule", pd.Series([""])).iloc[0] if len(cand) else ""),
    }
    return detail, summary, tier_summary, settings


def biosynthetic_plausibility_benchmark_v3(
    chemistry: pd.DataFrame,
    fingerprints: list[Any],
    resolved_edges: pd.DataFrame,
    pathway_name: str,
    max_trials: int = 20,
    decoys_per_trial: int = 20,
    random_seed: int = 42,
    plantcyc_reference: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    """
    Engine v3 benchmark.

    Positive:
        a true member of a curated PlantCyc pathway, assessed against the
        remaining pathway compounds as if they were the observed study context.

    Negative controls:
        hard structural decoys chosen for high Morgan similarity to the context,
        but excluded if they belong to the gold pathway or are directly connected
        to the context by a curated reaction.

    This asks whether v3 distinguishes biosynthetic plausibility from mere
    structural resemblance.
    """
    trials = build_benchmark_trials(
        resolved_edges=resolved_edges,
        chemistry=chemistry,
        pathway_name=pathway_name,
        plantcyc_reference=plantcyc_reference,
    )
    if not trials:
        raise ValueError("No eligible PlantCyc pathways for Engine v3 benchmark.")

    rng = np.random.default_rng(random_seed)
    if max_trials < len(trials):
        chosen = rng.choice(len(trials), size=max_trials, replace=False)
        trials = [trials[int(i)] for i in chosen]

    id_to_pos = {
        str(record_id): pos
        for pos, record_id in enumerate(chemistry["record_id"].astype(str))
    }

    working = resolved_edges.copy()
    working["atlas_source_id"] = working["atlas_source_id"].fillna("").astype(str)
    working["atlas_target_id"] = working["atlas_target_id"].fillna("").astype(str)
    working["pathway"] = working.get(
        "pathway", pd.Series("", index=working.index)
    ).fillna("").astype(str)

    # Global pathway membership for excluding false-negative decoys.
    memberships: dict[str, set[str]] = defaultdict(set)
    adjacency: dict[str, set[str]] = defaultdict(set)
    for _, edge in working.iterrows():
        src = str(edge.get("atlas_source_id", "")).strip()
        tgt = str(edge.get("atlas_target_id", "")).strip()
        pathway = str(edge.get("pathway", "")).strip()
        if src and tgt:
            adjacency[src].add(tgt)
            adjacency[tgt].add(src)
        if pathway:
            if src:
                memberships[src].add(pathway)
            if tgt:
                memberships[tgt].add(pathway)

    candidate_rows: list[dict[str, Any]] = []
    trial_rows: list[dict[str, Any]] = []

    all_ids = chemistry["record_id"].astype(str).tolist()

    for trial_number, trial in enumerate(trials, start=1):
        true_id = str(trial["hidden_id"])
        true_pathway = str(trial["true_pathway"])
        context_ids = [
            str(x) for x in trial["pathway_node_ids"]
            if str(x) != true_id and str(x) in id_to_pos
        ]
        if len(context_ids) < 2 or true_id not in id_to_pos:
            continue

        context_positions = [id_to_pos[x] for x in context_ids]

        # Hard-decoy similarity: best similarity to any context compound.
        best_context_similarity = np.zeros(len(chemistry), dtype=float)
        for context_pos in context_positions:
            sims = np.asarray(
                DataStructs.BulkTanimotoSimilarity(
                    fingerprints[context_pos], fingerprints
                ),
                dtype=float,
            )
            best_context_similarity = np.maximum(best_context_similarity, sims)

        forbidden = set(context_ids) | {true_id}

        # Exclude compounds in the gold pathway and direct curated neighbors of
        # the visible context, because these could be legitimate biosynthetic
        # alternatives rather than true negatives.
        for cid in all_ids:
            if true_pathway and true_pathway in memberships.get(cid, set()):
                forbidden.add(cid)
        for cid in context_ids:
            forbidden.update(adjacency.get(cid, set()))

        eligible_positions = [
            i for i, cid in enumerate(all_ids)
            if cid not in forbidden
        ]
        if not eligible_positions:
            continue

        eligible_positions.sort(
            key=lambda i: best_context_similarity[i],
            reverse=True,
        )
        decoy_positions = eligible_positions[: max(1, int(decoys_per_trial))]
        decoy_ids = [all_ids[i] for i in decoy_positions]

        evaluated = [(true_id, 1, "true pathway compound")]
        evaluated.extend((cid, 0, "hard structural decoy") for cid in decoy_ids)

        local_rows = []
        for cid, label, role in evaluated:
            score_info = _v3_candidate_context_score(
                candidate_id=cid,
                context_ids=context_ids,
                chemistry=chemistry,
                fingerprints=fingerprints,
                resolved_edges=working,
                id_to_pos=id_to_pos,
            )
            pos = id_to_pos[cid]
            chem_row = chemistry.iloc[pos]
            row = {
                "trial": trial_number,
                "true_pathway": true_pathway,
                "true_pathway_id": str(trial.get("true_pathway_id", "")),
                "context_size": len(context_ids),
                "candidate_id": cid,
                "candidate_name": str(chem_row.get("name", "")),
                "label": int(label),
                "benchmark_role": role,
                "class": str(chem_row.get("class", "")),
                "superclass": str(chem_row.get("superclass", "")),
                "types": str(chem_row.get("types", "")),
                "classification_used_in_score": False,
                "hard_decoy_similarity_to_context": float(
                    best_context_similarity[pos]
                ),
                **score_info,
            }
            candidate_rows.append(row)
            local_rows.append(row)

        local = pd.DataFrame(local_rows).sort_values(
            ["v3_score", "structural_score"],
            ascending=[False, False],
        ).reset_index(drop=True)
        true_rank = int(local.index[local["label"].eq(1)][0]) + 1
        true_score = float(local.loc[local["label"].eq(1), "v3_score"].iloc[0])
        best_decoy = float(local.loc[local["label"].eq(0), "v3_score"].max())
        trial_rows.append(
            {
                "trial": trial_number,
                "true_pathway": true_pathway,
                "true_pathway_id": str(trial.get("true_pathway_id", "")),
                "hidden_id": true_id,
                "hidden_name": str(trial.get("hidden_name", "")),
                "context_size": len(context_ids),
                "decoys_tested": len(decoy_ids),
                "true_rank": true_rank,
                "top1_correct": int(true_rank == 1),
                "top3_correct": int(true_rank <= 3),
                "true_score": true_score,
                "best_decoy_score": best_decoy,
                "score_margin": true_score - best_decoy,
            }
        )

    candidates = pd.DataFrame(candidate_rows)
    trial_summary = pd.DataFrame(trial_rows)
    if candidates.empty or trial_summary.empty:
        raise ValueError("No Engine v3 plausibility benchmark trials could be completed.")

    labels = candidates["label"].to_numpy(dtype=int)
    scores = candidates["v3_score"].to_numpy(dtype=float)

    summary = {
        "trials": float(len(trial_summary)),
        "pathways_tested": float(trial_summary["true_pathway"].nunique()),
        "auroc": float(_binary_auc(labels, scores)),
        "auprc": float(_average_precision(labels, scores)),
        "top1_accuracy": float(trial_summary["top1_correct"].mean()),
        "top3_accuracy": float(trial_summary["top3_correct"].mean()),
        "median_true_rank": float(trial_summary["true_rank"].median()),
        "mean_true_rank": float(trial_summary["true_rank"].mean()),
        "median_score_margin": float(trial_summary["score_margin"].median()),
        "positive_median_score": float(
            candidates.loc[candidates["label"].eq(1), "v3_score"].median()
        ),
        "decoy_median_score": float(
            candidates.loc[candidates["label"].eq(0), "v3_score"].median()
        ),
        "median_decoy_similarity": float(
            candidates.loc[
                candidates["label"].eq(0),
                "hard_decoy_similarity_to_context",
            ].median()
        ),
    }
    return candidates, trial_summary, summary



def biosynthetic_adversarial_benchmark_v3(
    chemistry: pd.DataFrame,
    fingerprints: list[Any],
    resolved_edges: pd.DataFrame,
    pathway_name: str,
    max_trials: int = 20,
    pathway_decoys_per_trial: int = 10,
    neighbor_decoys_per_trial: int = 10,
    random_seed: int = 42,
    plantcyc_reference: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, float]]:
    """
    Engine v3 Benchmark Level 2 — Biosynthetic Adversarial Decoys.

    Positive:
        one true member of the gold-standard PlantCyc pathway.

    Adversarial alternatives:
      1. pathway decoy:
         a compound outside the gold pathway that nevertheless shares another
         curated pathway context with at least one visible compound.
      2. biosynthetic-neighbor decoy:
         a direct curated neighbor of at least one visible context compound,
         but not a member of the gold-standard pathway.

    These alternatives can be genuinely biosynthetically plausible. Therefore,
    Level 2 asks whether the true annotation is *more coherent with the complete
    observed context*, not whether every decoy is biologically impossible.
    """
    trials = build_benchmark_trials(
        resolved_edges=resolved_edges,
        chemistry=chemistry,
        pathway_name=pathway_name,
        plantcyc_reference=plantcyc_reference,
    )
    if not trials:
        raise ValueError(
            "No eligible PlantCyc pathways for Engine v3 Level 2 benchmark."
        )

    rng = np.random.default_rng(random_seed)
    if max_trials < len(trials):
        chosen = rng.choice(len(trials), size=max_trials, replace=False)
        trials = [trials[int(i)] for i in chosen]

    id_to_pos = {
        str(record_id): pos
        for pos, record_id in enumerate(chemistry["record_id"].astype(str))
    }

    working = resolved_edges.copy()
    working["atlas_source_id"] = (
        working["atlas_source_id"].fillna("").astype(str)
    )
    working["atlas_target_id"] = (
        working["atlas_target_id"].fillna("").astype(str)
    )
    working["pathway"] = working.get(
        "pathway", pd.Series("", index=working.index)
    ).fillna("").astype(str)

    memberships: dict[str, set[str]] = defaultdict(set)
    adjacency: dict[str, set[str]] = defaultdict(set)

    for _, edge in working.iterrows():
        src = str(edge.get("atlas_source_id", "")).strip()
        tgt = str(edge.get("atlas_target_id", "")).strip()
        pathway = str(edge.get("pathway", "")).strip()
        if src and tgt:
            adjacency[src].add(tgt)
            adjacency[tgt].add(src)
        if pathway:
            if src:
                memberships[src].add(pathway)
            if tgt:
                memberships[tgt].add(pathway)

    all_ids = chemistry["record_id"].astype(str).tolist()
    candidate_rows: list[dict[str, Any]] = []
    trial_rows: list[dict[str, Any]] = []

    for trial_number, trial in enumerate(trials, start=1):
        true_id = str(trial["hidden_id"])
        true_pathway = str(trial["true_pathway"])
        context_ids = [
            str(x)
            for x in trial["pathway_node_ids"]
            if str(x) != true_id and str(x) in id_to_pos
        ]
        if len(context_ids) < 2 or true_id not in id_to_pos:
            continue

        context_set = set(context_ids)
        context_positions = [id_to_pos[x] for x in context_ids]

        # Structural hardness used only to choose the most challenging
        # alternatives within each biosynthetic adversarial category.
        best_context_similarity = np.zeros(len(chemistry), dtype=float)
        for context_pos in context_positions:
            sims = np.asarray(
                DataStructs.BulkTanimotoSimilarity(
                    fingerprints[context_pos],
                    fingerprints,
                ),
                dtype=float,
            )
            best_context_similarity = np.maximum(
                best_context_similarity,
                sims,
            )

        # All alternative candidates must be outside the gold pathway.
        def outside_gold(cid: str) -> bool:
            return true_pathway not in memberships.get(cid, set())

        # ----------------------------------------------------
        # A) Biosynthetic-neighbor decoys
        # ----------------------------------------------------
        neighbor_pool: set[str] = set()
        for context_id in context_ids:
            neighbor_pool.update(adjacency.get(context_id, set()))

        neighbor_pool -= context_set
        neighbor_pool.discard(true_id)
        neighbor_pool = {
            cid
            for cid in neighbor_pool
            if cid in id_to_pos and outside_gold(cid)
        }

        neighbor_ranked = sorted(
            neighbor_pool,
            key=lambda cid: best_context_similarity[id_to_pos[cid]],
            reverse=True,
        )
        neighbor_ids = neighbor_ranked[
            : max(0, int(neighbor_decoys_per_trial))
        ]

        # ----------------------------------------------------
        # B) Pathway decoys
        # ----------------------------------------------------
        # Context pathways other than the gold pathway.
        alternative_context_pathways: set[str] = set()
        for context_id in context_ids:
            alternative_context_pathways.update(
                memberships.get(context_id, set())
            )
        alternative_context_pathways.discard(true_pathway)

        pathway_pool: set[str] = set()
        if alternative_context_pathways:
            for cid in all_ids:
                if cid in context_set or cid == true_id:
                    continue
                if not outside_gold(cid):
                    continue
                if cid in neighbor_pool:
                    # Keep the two adversarial categories non-overlapping.
                    continue
                if memberships.get(cid, set()) & alternative_context_pathways:
                    pathway_pool.add(cid)

        # If a pathway has no secondary memberships, use compounds from other
        # curated pathways that are within two graph steps of the context.
        if len(pathway_pool) < int(pathway_decoys_per_trial):
            second_shell: set[str] = set()
            for context_id in context_ids:
                for first in adjacency.get(context_id, set()):
                    second_shell.update(adjacency.get(first, set()))
            for cid in second_shell:
                if (
                    cid in id_to_pos
                    and cid not in context_set
                    and cid != true_id
                    and cid not in neighbor_pool
                    and outside_gold(cid)
                    and memberships.get(cid, set())
                ):
                    pathway_pool.add(cid)

        pathway_ranked = sorted(
            pathway_pool,
            key=lambda cid: best_context_similarity[id_to_pos[cid]],
            reverse=True,
        )
        pathway_ids = pathway_ranked[
            : max(0, int(pathway_decoys_per_trial))
        ]

        # Need at least one adversarial alternative.
        if not neighbor_ids and not pathway_ids:
            continue

        evaluated = [
            (true_id, 1, "true pathway compound")
        ]
        evaluated.extend(
            (cid, 0, "biosynthetic-neighbor decoy")
            for cid in neighbor_ids
        )
        evaluated.extend(
            (cid, 0, "pathway decoy")
            for cid in pathway_ids
        )

        local_rows: list[dict[str, Any]] = []

        for cid, label, role in evaluated:
            score_info = _v3_candidate_context_score(
                candidate_id=cid,
                context_ids=context_ids,
                chemistry=chemistry,
                fingerprints=fingerprints,
                resolved_edges=working,
                id_to_pos=id_to_pos,
            )
            pos = id_to_pos[cid]
            chem_row = chemistry.iloc[pos]
            cid_memberships = memberships.get(cid, set())

            row = {
                "trial": trial_number,
                "true_pathway": true_pathway,
                "true_pathway_id": str(
                    trial.get("true_pathway_id", "")
                ),
                "hidden_id": true_id,
                "hidden_name": str(
                    trial.get("hidden_name", "")
                ),
                "context_size": len(context_ids),
                "candidate_id": cid,
                "candidate_name": str(chem_row.get("name", "")),
                "label": int(label),
                "challenge_type": role,
                "candidate_pathways": "|".join(
                    sorted(cid_memberships)
                ),
                "class": str(chem_row.get("class", "")),
                "superclass": str(
                    chem_row.get("superclass", "")
                ),
                "types": str(chem_row.get("types", "")),
                "classification_used_in_score": False,
                "structural_similarity_to_context": float(
                    best_context_similarity[pos]
                ),
                **score_info,
            }
            candidate_rows.append(row)
            local_rows.append(row)

        local = pd.DataFrame(local_rows)

        local_v3 = local.sort_values(
            ["v3_score", "structural_score"],
            ascending=[False, False],
        ).reset_index(drop=True)

        local_v31 = local.sort_values(
            ["v31_score", "global_context_coherence", "structural_score"],
            ascending=[False, False, False],
        ).reset_index(drop=True)

        true_row_v3 = local_v3.loc[
            local_v3["label"].eq(1)
        ].iloc[0]
        true_score = float(true_row_v3["v3_score"])
        true_rank = int(
            local_v3.index[local_v3["label"].eq(1)][0]
        ) + 1

        true_row_v31 = local_v31.loc[
            local_v31["label"].eq(1)
        ].iloc[0]
        true_score_v31 = float(
            true_row_v31["v31_score"]
        )
        true_rank_v31 = int(
            local_v31.index[local_v31["label"].eq(1)][0]
        ) + 1

        decoys = local_v3.loc[
            local_v3["label"].eq(0)
        ].copy()
        best_decoy_row = decoys.iloc[0]

        decoys_v31 = local_v31.loc[
            local_v31["label"].eq(0)
        ].copy()
        best_decoy_row_v31 = decoys_v31.iloc[0]

        neighbor_decoys = decoys.loc[
            decoys["challenge_type"].eq(
                "biosynthetic-neighbor decoy"
            )
        ]
        pathway_decoys = decoys.loc[
            decoys["challenge_type"].eq(
                "pathway decoy"
            )
        ]

        trial_rows.append(
            {
                "trial": trial_number,
                "true_pathway": true_pathway,
                "true_pathway_id": str(
                    trial.get("true_pathway_id", "")
                ),
                "hidden_id": true_id,
                "hidden_name": str(
                    trial.get("hidden_name", "")
                ),
                "context_size": len(context_ids),
                "neighbor_decoys_tested": len(neighbor_decoys),
                "pathway_decoys_tested": len(pathway_decoys),
                "total_adversarial_decoys": len(decoys),
                "true_rank": true_rank,
                "top1_correct": int(true_rank == 1),
                "top3_correct": int(true_rank <= 3),
                "true_score": true_score,
                "best_adversarial_score": float(
                    best_decoy_row["v3_score"]
                ),
                "best_adversarial_type": str(
                    best_decoy_row["challenge_type"]
                ),
                "best_adversarial_id": str(
                    best_decoy_row["candidate_id"]
                ),
                "best_adversarial_name": str(
                    best_decoy_row["candidate_name"]
                ),
                "score_margin": true_score
                - float(best_decoy_row["v3_score"]),

                # Engine v3.1 — global-context coherence
                "true_rank_v31": true_rank_v31,
                "top1_correct_v31": int(true_rank_v31 == 1),
                "top3_correct_v31": int(true_rank_v31 <= 3),
                "true_score_v31": true_score_v31,
                "best_adversarial_score_v31": float(
                    best_decoy_row_v31["v31_score"]
                ),
                "best_adversarial_type_v31": str(
                    best_decoy_row_v31["challenge_type"]
                ),
                "best_adversarial_id_v31": str(
                    best_decoy_row_v31["candidate_id"]
                ),
                "best_adversarial_name_v31": str(
                    best_decoy_row_v31["candidate_name"]
                ),
                "score_margin_v31": true_score_v31
                - float(best_decoy_row_v31["v31_score"]),

                "best_neighbor_score": (
                    float(neighbor_decoys["v3_score"].max())
                    if not neighbor_decoys.empty
                    else np.nan
                ),
                "best_pathway_decoy_score": (
                    float(pathway_decoys["v3_score"].max())
                    if not pathway_decoys.empty
                    else np.nan
                ),
            }
        )

    candidates = pd.DataFrame(candidate_rows)
    trials_df = pd.DataFrame(trial_rows)

    if candidates.empty or trials_df.empty:
        raise ValueError(
            "No Engine v3 Level 2 adversarial trials could be completed."
        )

    labels = candidates["label"].to_numpy(dtype=int)
    scores = candidates["v3_score"].to_numpy(dtype=float)

    # Pairwise true-vs-decoy performance by adversarial type.
    pairwise_rows: list[dict[str, Any]] = []
    for trial_id, group in candidates.groupby("trial"):
        positive = group.loc[group["label"].eq(1)]
        if positive.empty:
            continue
        true_score = float(positive.iloc[0]["v3_score"])

        for _, decoy in group.loc[group["label"].eq(0)].iterrows():
            decoy_score = float(decoy["v3_score"])
            pairwise_rows.append(
                {
                    "trial": int(trial_id),
                    "challenge_type": str(
                        decoy["challenge_type"]
                    ),
                    "true_score": true_score,
                    "decoy_score": decoy_score,
                    "score_margin": true_score - decoy_score,
                    "true_wins": int(true_score > decoy_score),
                    "tie": int(
                        np.isclose(true_score, decoy_score)
                    ),
                    "true_score_v31": float(
                        group.loc[
                            group["label"].eq(1),
                            "v31_score",
                        ].iloc[0]
                    ),
                    "decoy_score_v31": float(
                        decoy["v31_score"]
                    ),
                    "score_margin_v31": float(
                        group.loc[
                            group["label"].eq(1),
                            "v31_score",
                        ].iloc[0]
                    ) - float(decoy["v31_score"]),
                    "true_wins_v31": int(
                        float(
                            group.loc[
                                group["label"].eq(1),
                                "v31_score",
                            ].iloc[0]
                        )
                        > float(decoy["v31_score"])
                    ),
                }
            )

    pairwise = pd.DataFrame(pairwise_rows)

    type_summary = (
        pairwise.groupby("challenge_type", dropna=False)
        .agg(
            comparisons=("trial", "count"),
            true_win_rate=("true_wins", "mean"),
            tie_rate=("tie", "mean"),
            median_margin=("score_margin", "median"),
            mean_margin=("score_margin", "mean"),
            median_decoy_score=("decoy_score", "median"),
            true_win_rate_v31=("true_wins_v31", "mean"),
            median_margin_v31=("score_margin_v31", "median"),
            mean_margin_v31=("score_margin_v31", "mean"),
            median_decoy_score_v31=("decoy_score_v31", "median"),
        )
        .reset_index()
    )

    summary = {
        "trials": float(len(trials_df)),
        "pathways_tested": float(
            trials_df["true_pathway"].nunique()
        ),
        "challenge_auroc": float(_binary_auc(labels, scores)),
        "challenge_auprc": float(
            _average_precision(labels, scores)
        ),
        "top1_accuracy": float(
            trials_df["top1_correct"].mean()
        ),
        "top3_accuracy": float(
            trials_df["top3_correct"].mean()
        ),
        "median_true_rank": float(
            trials_df["true_rank"].median()
        ),
        "mean_true_rank": float(
            trials_df["true_rank"].mean()
        ),
        "median_score_margin": float(
            trials_df["score_margin"].median()
        ),
        "positive_median_score": float(
            candidates.loc[
                candidates["label"].eq(1),
                "v3_score",
            ].median()
        ),
        "adversarial_median_score": float(
            candidates.loc[
                candidates["label"].eq(0),
                "v3_score",
            ].median()
        ),
        "median_adversarial_similarity": float(
            candidates.loc[
                candidates["label"].eq(0),
                "structural_similarity_to_context",
            ].median()
        ),
        "negative_margin_fraction": float(
            trials_df["score_margin"].lt(0).mean()
        ),

        # Engine v3.1 optimized metrics
        "v31_challenge_auroc": float(
            _binary_auc(
                labels,
                candidates["v31_score"].to_numpy(dtype=float),
            )
        ),
        "v31_challenge_auprc": float(
            _average_precision(
                labels,
                candidates["v31_score"].to_numpy(dtype=float),
            )
        ),
        "v31_top1_accuracy": float(
            trials_df["top1_correct_v31"].mean()
        ),
        "v31_top3_accuracy": float(
            trials_df["top3_correct_v31"].mean()
        ),
        "v31_median_true_rank": float(
            trials_df["true_rank_v31"].median()
        ),
        "v31_mean_true_rank": float(
            trials_df["true_rank_v31"].mean()
        ),
        "v31_median_score_margin": float(
            trials_df["score_margin_v31"].median()
        ),
        "v31_positive_median_score": float(
            candidates.loc[
                candidates["label"].eq(1),
                "v31_score",
            ].median()
        ),
        "v31_adversarial_median_score": float(
            candidates.loc[
                candidates["label"].eq(0),
                "v31_score",
            ].median()
        ),
        "v31_negative_margin_fraction": float(
            trials_df["score_margin_v31"].lt(0).mean()
        ),
    }

    return candidates, trials_df, type_summary, summary



def diagnose_v31_negative_margin_trials(
    candidates: pd.DataFrame,
    trials_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Diagnose why the strongest adversarial candidate outranked the true
    annotation under Engine v3.1.

    The diagnostic does not change any ranking or weight. It decomposes the
    existing v3.1 score into interpretable weighted contributions.
    """
    if candidates is None or candidates.empty or trials_df is None or trials_df.empty:
        return pd.DataFrame()

    failing = trials_df.loc[
        pd.to_numeric(
            trials_df.get(
                "score_margin_v31",
                pd.Series(np.nan, index=trials_df.index),
            ),
            errors="coerce",
        ).lt(0)
    ].copy()

    if failing.empty:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []

    component_specs = [
        (
            "reaction",
            "reaction_score",
            V31_WEIGHTS["curated_reaction_support"],
        ),
        (
            "pathway",
            "pathway_score",
            V31_WEIGHTS["co_detected_pathway"],
        ),
        (
            "nearest_network",
            "network_score",
            V31_WEIGHTS["network_context"],
        ),
        (
            "global_context",
            "global_context_coherence",
            V31_WEIGHTS["global_context_coherence"],
        ),
        (
            "structure",
            "structural_score",
            V31_WEIGHTS["structural_context"],
        ),
    ]

    for _, trial_row in failing.iterrows():
        trial_id = int(trial_row["trial"])
        group = candidates.loc[candidates["trial"].eq(trial_id)].copy()
        if group.empty or not group["label"].eq(1).any():
            continue

        true_row = group.loc[group["label"].eq(1)].iloc[0]
        adversaries = group.loc[group["label"].eq(0)].copy()
        if adversaries.empty:
            continue

        best_decoy = adversaries.sort_values(
            ["v31_score", "global_context_coherence", "structural_score"],
            ascending=[False, False, False],
        ).iloc[0]

        contribution_deltas: dict[str, float] = {}
        raw_deltas: dict[str, float] = {}

        for label, column, weight in component_specs:
            true_value = safe_float(true_row.get(column, 0.0), 0.0)
            decoy_value = safe_float(best_decoy.get(column, 0.0), 0.0)

            # Positive = advantage to decoy.
            raw_deltas[label] = decoy_value - true_value
            contribution_deltas[label] = weight * (
                decoy_value - true_value
            )

        dominant_component = max(
            contribution_deltas,
            key=lambda key: contribution_deltas[key],
        )
        dominant_advantage = contribution_deltas[dominant_component]

        margin = safe_float(
            trial_row.get("score_margin_v31", np.nan),
            np.nan,
        )

        true_global = safe_float(
            true_row.get("global_context_coherence", 0.0),
            0.0,
        )
        decoy_global = safe_float(
            best_decoy.get("global_context_coherence", 0.0),
            0.0,
        )

        true_reaction_cov = safe_float(
            true_row.get("direct_reaction_coverage", 0.0),
            0.0,
        )
        decoy_reaction_cov = safe_float(
            best_decoy.get("direct_reaction_coverage", 0.0),
            0.0,
        )
        true_path_cov = safe_float(
            true_row.get("pathway_coverage", 0.0),
            0.0,
        )
        decoy_path_cov = safe_float(
            best_decoy.get("pathway_coverage", 0.0),
            0.0,
        )
        true_net_cov = safe_float(
            true_row.get("mean_network_coverage", 0.0),
            0.0,
        )
        decoy_net_cov = safe_float(
            best_decoy.get("mean_network_coverage", 0.0),
            0.0,
        )

        # Conservative ambiguity flag: the two candidates score very closely
        # and both exhibit broad biosynthetic context support.
        likely_ambiguity = bool(
            np.isfinite(margin)
            and abs(margin) <= 0.05
            and min(true_global, decoy_global) >= 0.55
        )

        if likely_ambiguity:
            interpretation = (
                "Likely biosynthetic ambiguity: true annotation and adversarial "
                "alternative are both strongly supported by the observed context."
            )
        elif dominant_component == "global_context":
            interpretation = (
                "Adversary explains a broader fraction of the observed biosynthetic "
                "context."
            )
        elif dominant_component == "reaction":
            interpretation = (
                "Adversary has stronger direct curated-reaction support."
            )
        elif dominant_component == "pathway":
            interpretation = (
                "Adversary shares more curated pathway context with the observed set."
            )
        elif dominant_component == "nearest_network":
            interpretation = (
                "Adversary is closer to at least one observed compound in the curated network."
            )
        elif dominant_component == "structure":
            interpretation = (
                "Adversary gains mainly from stronger structural similarity."
            )
        else:
            interpretation = "Mixed evidence advantage."

        rows.append(
            {
                "trial": trial_id,
                "true_pathway": str(trial_row.get("true_pathway", "")),
                "true_pathway_id": str(
                    trial_row.get("true_pathway_id", "")
                ),
                "true_id": str(true_row.get("candidate_id", "")),
                "true_name": str(true_row.get("candidate_name", "")),
                "true_v31_score": safe_float(
                    true_row.get("v31_score", np.nan), np.nan
                ),
                "adversarial_id": str(
                    best_decoy.get("candidate_id", "")
                ),
                "adversarial_name": str(
                    best_decoy.get("candidate_name", "")
                ),
                "adversarial_type": str(
                    best_decoy.get("challenge_type", "")
                ),
                "adversarial_v31_score": safe_float(
                    best_decoy.get("v31_score", np.nan), np.nan
                ),
                "score_margin_v31": margin,
                "dominant_advantage": dominant_component,
                "dominant_weighted_advantage": dominant_advantage,
                "likely_biosynthetic_ambiguity": likely_ambiguity,
                "interpretation": interpretation,

                # Raw component comparison
                "true_reaction_score": safe_float(
                    true_row.get("reaction_score", 0.0), 0.0
                ),
                "decoy_reaction_score": safe_float(
                    best_decoy.get("reaction_score", 0.0), 0.0
                ),
                "delta_reaction": raw_deltas["reaction"],

                "true_pathway_score": safe_float(
                    true_row.get("pathway_score", 0.0), 0.0
                ),
                "decoy_pathway_score": safe_float(
                    best_decoy.get("pathway_score", 0.0), 0.0
                ),
                "delta_pathway": raw_deltas["pathway"],

                "true_network_score": safe_float(
                    true_row.get("network_score", 0.0), 0.0
                ),
                "decoy_network_score": safe_float(
                    best_decoy.get("network_score", 0.0), 0.0
                ),
                "delta_nearest_network": raw_deltas["nearest_network"],

                "true_global_context": true_global,
                "decoy_global_context": decoy_global,
                "delta_global_context": raw_deltas["global_context"],

                "true_structural_score": safe_float(
                    true_row.get("structural_score", 0.0), 0.0
                ),
                "decoy_structural_score": safe_float(
                    best_decoy.get("structural_score", 0.0), 0.0
                ),
                "delta_structure": raw_deltas["structure"],

                # Coverage decomposition
                "true_direct_reaction_coverage": true_reaction_cov,
                "decoy_direct_reaction_coverage": decoy_reaction_cov,
                "delta_direct_reaction_coverage": (
                    decoy_reaction_cov - true_reaction_cov
                ),
                "true_pathway_coverage": true_path_cov,
                "decoy_pathway_coverage": decoy_path_cov,
                "delta_pathway_coverage": decoy_path_cov - true_path_cov,
                "true_mean_network_coverage": true_net_cov,
                "decoy_mean_network_coverage": decoy_net_cov,
                "delta_mean_network_coverage": decoy_net_cov - true_net_cov,

                "true_direct_reactions": str(
                    true_row.get("direct_reactions", "")
                ),
                "decoy_direct_reactions": str(
                    best_decoy.get("direct_reactions", "")
                ),
                "true_shared_pathways": str(
                    true_row.get("shared_pathways", "")
                ),
                "decoy_shared_pathways": str(
                    best_decoy.get("shared_pathways", "")
                ),
            }
        )

    result = pd.DataFrame(rows)
    if not result.empty:
        result = result.sort_values(
            ["likely_biosynthetic_ambiguity", "score_margin_v31"],
            ascending=[False, True],
        ).reset_index(drop=True)

    return result


def random_recall_baseline(k: int, candidate_universe: int) -> float:
    """Expected Recall@k for a uniformly random ranking."""
    if candidate_universe <= 0:
        return 0.0
    return min(float(k) / float(candidate_universe), 1.0)


# =========================================================
# VISUALIZATION
# =========================================================
def pathway_group(node: dict[str, Any], grouping: str) -> str:
    key = grouping.lower()
    value = str(node.get(key, "")).strip()
    return value or "Unassigned"


def edge_display_label(data: dict[str, Any], mode: str) -> str:
    """Create a concise edge label for the selected network-label mode."""
    if mode == "None":
        return ""

    reaction = str(data.get("reaction", data.get("relationship", ""))).strip()
    enzyme = str(data.get("enzyme", "")).strip()
    pathway = str(data.get("pathway", "")).strip()
    ec = str(data.get("ec_numbers", "")).strip()

    if mode == "Reaction":
        return reaction
    if mode == "Enzyme":
        return enzyme or reaction
    if mode == "Pathway":
        return pathway
    if mode == "EC number":
        return ec
    if mode == "Reaction + enzyme":
        parts = [x for x in [reaction, enzyme] if x]
        return " · ".join(parts)
    if mode == "Enzyme + EC":
        parts = [x for x in [enzyme, f"EC {ec}" if ec else ""] if x]
        return " · ".join(parts)
    return reaction


def cytoscape_style_xml() -> bytes:
    """
    Cytoscape VizMap style matching the Atlas node/edge semantics.

    The file can be imported in Cytoscape via:
    Style panel > menu > Import Visual Styles.
    """
    xml = """<?xml version="1.0" encoding="UTF-8"?>
<vizmap id="VizMap" documentVersion="3.0">
  <visualStyle name="Biosynthetic Plausibility Mapper">
    <network>
      <visualProperty name="NETWORK_BACKGROUND_PAINT" default="#FFFFFF"/>
    </network>
    <node>
      <visualProperty name="NODE_FILL_COLOR" default="#7EA6C9">
        <discreteMapping attributeName="role" attributeType="string">
          <discreteMappingEntry attributeValue="detected" value="#D62728"/>
          <discreteMappingEntry attributeValue="curated" value="#2CA02C"/>
          <discreteMappingEntry attributeValue="candidate" value="#7EA6C9"/>
          <discreteMappingEntry attributeValue="orphan" value="#B6B6B6"/>
        </discreteMapping>
      </visualProperty>
      <visualProperty name="NODE_SHAPE" default="ELLIPSE">
        <discreteMapping attributeName="role" attributeType="string">
          <discreteMappingEntry attributeValue="detected" value="DIAMOND"/>
          <discreteMappingEntry attributeValue="curated" value="RECTANGLE"/>
          <discreteMappingEntry attributeValue="candidate" value="ELLIPSE"/>
          <discreteMappingEntry attributeValue="orphan" value="ELLIPSE"/>
        </discreteMapping>
      </visualProperty>
      <visualProperty name="NODE_SIZE" default="30.0">
        <discreteMapping attributeName="role" attributeType="string">
          <discreteMappingEntry attributeValue="detected" value="55.0"/>
          <discreteMappingEntry attributeValue="curated" value="40.0"/>
          <discreteMappingEntry attributeValue="candidate" value="25.0"/>
          <discreteMappingEntry attributeValue="orphan" value="20.0"/>
        </discreteMapping>
      </visualProperty>
      <visualProperty name="NODE_BORDER_WIDTH" default="1.0">
        <discreteMapping attributeName="role" attributeType="string">
          <discreteMappingEntry attributeValue="detected" value="5.0"/>
          <discreteMappingEntry attributeValue="curated" value="2.0"/>
          <discreteMappingEntry attributeValue="candidate" value="1.0"/>
          <discreteMappingEntry attributeValue="orphan" value="1.0"/>
        </discreteMapping>
      </visualProperty>
      <visualProperty name="NODE_LABEL" default="">
        <passthroughMapping attributeName="label" attributeType="string"/>
      </visualProperty>
    </node>
    <edge>
      <visualProperty name="EDGE_STROKE_UNSELECTED_PAINT" default="#777777">
        <discreteMapping attributeName="edge_type" attributeType="string">
          <discreteMappingEntry attributeValue="curated" value="#228B22"/>
          <discreteMappingEntry attributeValue="inferred" value="#777777"/>
          <discreteMappingEntry attributeValue="neighborhood" value="#B0B0B0"/>
        </discreteMapping>
      </visualProperty>
      <visualProperty name="EDGE_LINE_TYPE" default="SOLID">
        <discreteMapping attributeName="edge_type" attributeType="string">
          <discreteMappingEntry attributeValue="curated" value="SOLID"/>
          <discreteMappingEntry attributeValue="inferred" value="LONG_DASH"/>
          <discreteMappingEntry attributeValue="neighborhood" value="DOT"/>
        </discreteMapping>
      </visualProperty>
      <visualProperty name="EDGE_WIDTH" default="1.0">
        <discreteMapping attributeName="edge_type" attributeType="string">
          <discreteMappingEntry attributeValue="curated" value="3.0"/>
          <discreteMappingEntry attributeValue="inferred" value="1.5"/>
          <discreteMappingEntry attributeValue="neighborhood" value="1.0"/>
        </discreteMapping>
      </visualProperty>
      <visualProperty name="EDGE_TARGET_ARROW_SHAPE" default="NONE">
        <discreteMapping attributeName="edge_type" attributeType="string">
          <discreteMappingEntry attributeValue="curated" value="DELTA"/>
          <discreteMappingEntry attributeValue="inferred" value="NONE"/>
          <discreteMappingEntry attributeValue="neighborhood" value="NONE"/>
        </discreteMapping>
      </visualProperty>
      <visualProperty name="EDGE_LABEL" default="">
        <passthroughMapping attributeName="reaction" attributeType="string"/>
      </visualProperty>
    </edge>
  </visualStyle>
</vizmap>
"""
    return xml.encode("utf-8")


def filter_graph_roles(
    graph: nx.DiGraph,
    show_detected: bool = True,
    show_curated: bool = True,
    show_candidates: bool = True,
    show_orphans: bool = False,
) -> nx.DiGraph:
    """Return a display-only subgraph containing the selected node roles."""
    allowed = set()
    if show_detected:
        allowed.add("detected")
    if show_curated:
        allowed.add("curated")
    if show_candidates:
        allowed.add("candidate")
    if show_orphans:
        allowed.add("orphan")

    visible_nodes = [
        node_id
        for node_id, data in graph.nodes(data=True)
        if str(data.get("role", "candidate")) in allowed
    ]
    return graph.subgraph(visible_nodes).copy()


def network_html(
    graph: nx.DiGraph,
    view_mode: str,
    grouping: str,
    edge_label_mode: str,
    physics_enabled: bool,
    show_curated_labels: bool = True,
    show_candidate_labels: bool = False,
    show_orphan_labels: bool = False,
) -> str:
    directed = view_mode == "Pathway view"
    net = Network(
        height="780px",
        width="100%",
        bgcolor="#FFFFFF",
        font_color="#202124",
        directed=directed,
        notebook=False,
        cdn_resources="in_line",
    )

    if view_mode == "Pathway view":
        physics = {
            "enabled": physics_enabled,
            "solver": "hierarchicalRepulsion",
            "hierarchicalRepulsion": {"nodeDistance": 150, "centralGravity": 0.0, "springLength": 120},
            "stabilization": {"iterations": 300},
        }
        layout = {
            "hierarchical": {
                "enabled": True,
                "direction": "LR",
                "sortMethod": "directed",
                "levelSeparation": 190,
                "nodeSpacing": 120,
                "treeSpacing": 220,
            }
        }
    else:
        physics = {
            "enabled": physics_enabled,
            "solver": "forceAtlas2Based",
            "forceAtlas2Based": {
                "gravitationalConstant": -70,
                "centralGravity": 0.01,
                "springLength": 140,
                "springConstant": 0.05,
                "avoidOverlap": 0.6,
            },
            "stabilization": {"iterations": 450},
        }
        layout = {"improvedLayout": True}

    net.set_options(
        json.dumps(
            {
                "interaction": {
                    "hover": True,
                    "navigationButtons": True,
                    "keyboard": True,
                    "multiselect": True,
                },
                "layout": layout,
                "physics": physics,
                "nodes": {
                    "font": {"face": "Arial", "size": 14},
                    "borderWidth": 1,
                },
                "edges": {
                    "smooth": {"enabled": True, "type": "dynamic"},
                    "font": {"face": "Arial", "size": 10, "align": "middle"},
                    "arrows": {"to": {"enabled": directed, "scaleFactor": 0.7}},
                },
            }
        )
    )

    group_names = sorted({pathway_group(data, grouping) for _, data in graph.nodes(data=True)})
    group_index = {name: index for index, name in enumerate(group_names)}

    for node_id, data in graph.nodes(data=True):
        role = str(data.get("role", "candidate"))
        detected = bool(data.get("detected", False))
        group_name = pathway_group(data, grouping)
        label = str(data.get("label", node_id))
        similarity = safe_float(data.get("similarity_to_hit", 0.0))

        # Strong visual hierarchy: role is encoded by shape, size, border,
        # opacity, and label policy in addition to color.
        node_style = {
            "detected": {
                "shape": "diamond",
                "size": 40,
                "background": "rgba(214,39,40,1.0)",
                "border": "#7A1010",
                "border_width": 5,
                "font_size": 17,
                "font_color": "#7A1010",
            },
            "curated": {
                "shape": "box",
                "size": 25,
                "background": "rgba(44,160,44,0.90)",
                "border": "#1B5E20",
                "border_width": 2,
                "font_size": 13,
                "font_color": "#1B4332",
            },
            "candidate": {
                "shape": "dot",
                "size": 14 + 9 * similarity,
                "background": "rgba(126,166,201,0.48)",
                "border": "rgba(75,85,99,0.65)",
                "border_width": 1,
                "font_size": 11,
                "font_color": "#4B5563",
            },
            "orphan": {
                "shape": "ellipse",
                "size": 14,
                "background": "rgba(182,182,182,0.35)",
                "border": "rgba(100,100,100,0.55)",
                "border_width": 1,
                "font_size": 10,
                "font_color": "#6B7280",
            },
        }.get(
            role,
            {
                "shape": "dot",
                "size": 16,
                "background": "rgba(126,166,201,0.45)",
                "border": "#4B5563",
                "border_width": 1,
                "font_size": 11,
                "font_color": "#4B5563",
            },
        )

        if detected:
            visible_label = label[:42]
        elif role == "curated":
            visible_label = label[:42] if show_curated_labels else ""
        elif role == "candidate":
            visible_label = label[:42] if show_candidate_labels else ""
        elif role == "orphan":
            visible_label = label[:42] if show_orphan_labels else ""
        else:
            visible_label = ""

        tooltip = (
            f"<b>{label}</b>"
            f"<br><b>ID:</b> {node_id}"
            f"<br><b>Formula:</b> {data.get('formula', '')}"
            f"<br><b>Exact mass:</b> {safe_float(data.get('exact_mass', 0.0)):.5f}"
            f"<br><b>Superclass:</b> {data.get('superclass') or 'Unassigned'}"
            f"<br><b>Class:</b> {data.get('class') or 'Unassigned'}"
            f"<br><b>Pathway:</b> {data.get('pathway') or 'Unassigned'}"
            f"<br><b>Pathway memberships:</b> {data.get('pathway_names') or 'None assigned'}"
            f"<br><b>Pathway count:</b> {int(safe_float(data.get('pathway_count', 0)))}"
            f"<br><b>Organism:</b> {data.get('organism') or 'Not available'}"
            f"<br><b>Database origin:</b> {data.get('database_origin') or data.get('source_database') or 'Not available'}"
            f"<br><b>Role:</b> {role}"
            f"<br><b>Similarity to nearest detected:</b> {similarity:.3f}"
            f"<br><small>{data.get('smiles', '')}</small>"
        )

        net.add_node(
            node_id,
            label=visible_label,
            title=tooltip,
            size=node_style["size"],
            shape=node_style["shape"],
            color={
                "background": node_style["background"],
                "border": node_style["border"],
                "highlight": {
                    "background": node_style["background"],
                    "border": node_style["border"],
                },
                "hover": {
                    "background": node_style["background"],
                    "border": node_style["border"],
                },
            },
            borderWidth=node_style["border_width"],
            borderWidthSelected=max(3, node_style["border_width"] + 2),
            font={
                "face": "Arial",
                "size": node_style["font_size"],
                "color": node_style["font_color"],
                "strokeWidth": 3 if detected else 0,
                "strokeColor": "#FFFFFF",
            },
            group=group_index[group_name],
        )

    for source, target, data in graph.edges(data=True):
        edge_type = str(data.get("edge_type", "inferred"))
        relationship = str(data.get("relationship", ""))
        confidence = safe_float(data.get("confidence", 0.0))
        style = {
            "curated": {
                "color": "rgba(34,139,34,0.92)",
                "dashes": False,
                "width": 3.4,
            },
            "inferred": {
                "color": "rgba(95,95,95,0.58)",
                "dashes": [9, 7],
                "width": 1.1 + 1.8 * confidence,
            },
            "neighborhood": {
                "color": "rgba(160,160,160,0.30)",
                "dashes": [2, 8],
                "width": 0.7 + 1.0 * confidence,
            },
        }.get(
            edge_type,
            {"color": "rgba(120,120,120,0.50)", "dashes": False, "width": 1.0},
        )

        tooltip = (
            f"<b>{relationship}</b>"
            f"<br><b>Type:</b> {edge_type}"
            f"<br><b>Reaction ID:</b> {data.get('reaction_id') or 'Not assigned'}"
            f"<br><b>Enzyme:</b> {data.get('enzyme') or 'Not assigned'}"
            f"<br><b>EC:</b> {data.get('ec_numbers') or 'Not assigned'}"
            f"<br><b>Pathway:</b> {data.get('pathway') or 'Not assigned'}"
            f"<br><b>Pathway ID:</b> {data.get('pathway_id') or 'Not assigned'}"
            f"<br><b>Source database:</b> {data.get('source_database') or 'Not assigned'}"
            f"<br><b>Evidence:</b> {data.get('evidence') or 'Not assigned'}"
            f"<br><b>Confidence:</b> {confidence:.3f}"
            f"<br><b>Mass difference:</b> {safe_float(data.get('mass_delta', 0.0)):.5f}"
        )
        is_directed = bool(data.get("directed", False)) and view_mode == "Pathway view"
        net.add_edge(
            source,
            target,
            title=tooltip,
            label=edge_display_label(data, edge_label_mode),
            color=style["color"],
            dashes=style["dashes"],
            width=style["width"],
            arrows="to" if is_directed else "",
        )

    # Generate the HTML in memory instead of using pyvis.save_graph().
    # On Windows, save_graph() may use the system cp1252 encoding and fail
    # when compound names or metadata contain Unicode characters.
    html = net.generate_html(notebook=False)
    if isinstance(html, bytes):
        html = html.decode("utf-8", errors="replace")
    html = str(html)

    legend_html = """
    <div style="
        position: fixed;
        top: 12px;
        left: 12px;
        z-index: 9999;
        background: rgba(255,255,255,0.94);
        border: 1px solid #D1D5DB;
        border-radius: 8px;
        padding: 9px 12px;
        font-family: Arial, sans-serif;
        font-size: 12px;
        line-height: 1.6;
        box-shadow: 0 2px 8px rgba(0,0,0,0.12);
        color: #202124;
    ">
      <div style="font-weight:700; margin-bottom:4px;">Node legend</div>
      <div><span style="color:#D62728;font-size:18px;">◆</span>&nbsp; Detected in study</div>
      <div><span style="color:#2CA02C;font-size:17px;">■</span>&nbsp; Curated pathway context</div>
      <div><span style="color:#7EA6C9;font-size:18px;">●</span>&nbsp; Candidate (structural / biosynthetic)</div>
      <div><span style="color:#A8A8A8;font-size:17px;">○</span>&nbsp; Orphan / unassigned</div>
      <div style="border-top:1px solid #E5E7EB;margin-top:5px;padding-top:5px;">
        <span style="color:#228B22;font-weight:700;">━━▶</span>&nbsp; Curated reaction<br>
        <span style="color:#666;">- - -</span>&nbsp; Inferred relationship<br>
        <span style="color:#AAA;">· · ·</span>&nbsp; Candidate neighborhood
      </div>
    </div>
    """

    if "</body>" in html:
        html = html.replace("</body>", legend_html + "</body>")
    else:
        html += legend_html
    return html


def graphml_bytes(graph: nx.DiGraph) -> bytes:
    export_graph = nx.DiGraph()
    for node, attrs in graph.nodes(data=True):
        clean = {k: ("" if v is None else v.item() if isinstance(v, np.generic) else v) for k, v in attrs.items()}
        export_graph.add_node(node, **clean)
    for source, target, attrs in graph.edges(data=True):
        clean = {k: ("" if v is None or (isinstance(v, float) and np.isnan(v)) else v.item() if isinstance(v, np.generic) else v) for k, v in attrs.items()}
        export_graph.add_edge(source, target, **clean)
    buffer = io.BytesIO()
    nx.write_graphml(export_graph, buffer)
    return buffer.getvalue()


# =========================================================
# INTERFACE
# =========================================================
def reset_results() -> None:
    for key in [
        "atlas_graph",
        "atlas_nodes",
        "atlas_edges",
        "atlas_matched",
        "atlas_unmatched",
        "atlas_resolved",
        "candidate_prioritization",
        "prospective_holdout_results",
        "prospective_holdout_summary",
        "prospective_holdout_tier_summary",
        "prospective_holdout_settings",
        "atlas_html",
        "atlas_html_signature",
        "benchmark_results",
        "benchmark_summary",
        "benchmark_v2a_results",
        "benchmark_v2a_summary",
        "benchmark_v2b_results",
        "benchmark_v2b_summary",
        "benchmark_v2c_results",
        "benchmark_v2c_summary",
        "benchmark_v2d_results",
        "benchmark_v2d_summary",
        "benchmark_settings",
        "v3_benchmark_candidates",
        "v3_benchmark_trials",
        "v3_benchmark_summary",
        "v3_benchmark_settings",
        "v3_l2_candidates",
        "v3_l2_trials_df",
        "v3_l2_type_summary",
        "v3_l2_summary",
        "v3_l2_settings",
        "experimental_v31_results",
        "experimental_v31_summary",
        "experimental_v31_diagnostics",
        "experimental_v31_review",
        "experimental_identity_reconciliation",
        "experimental_unsupported_coverage_audit",
        "experimental_unsupported_coverage_audit_summary",
        "experimental_biosynthetic_assessability",
        "experimental_biosynthetic_assessability_summary",
        "atlas_valid_structure_count",
        "atlas_chemistry",
        "atlas_fingerprints",
        "experimental_validation_audit",
        "experimental_validation_confusion",
        "experimental_validation_audit_summary",
        "experimental_validation_set_v2",
        "experimental_validation_set_v2_final_review",
        "experimental_validation_set_v2_final_summary",
        "experimental_direct_anchor_vs_current_state",
        "experimental_direct_anchor_vs_expected_v2",
        "atlas_build_signature",
        "benchmark_run_signature",
        "v3_benchmark_run_signature",
        "v3_l2_run_signature",
        "prospective_holdout_run_signature",
        "_benchmark_zip_snapshot_signature",
        "_benchmark_zip_snapshot_bytes",
        "_complete_zip_snapshot_signature",
        "_complete_zip_snapshot_bytes",
    ]:
        st.session_state.pop(key, None)


def main() -> None:
    st.title(APP_TITLE)

    # Clear stale Level 2 results once after upgrading to the v3.1 schema.
    if st.session_state.get("v31_state_schema_version") != V31_STATE_SCHEMA_VERSION:
        for stale_key in [
            "v3_l2_candidates",
            "v3_l2_trials_df",
            "v3_l2_type_summary",
            "v3_l2_summary",
            "v3_l2_settings",
            "experimental_v31_diagnostics",
            "experimental_v31_review",
            "experimental_v31_module_evidence",
            "candidate_prioritization",
            "prospective_holdout_results",
            "prospective_holdout_summary",
            "prospective_holdout_tier_summary",
            "prospective_holdout_settings",
            "atlas_build_signature",
            "benchmark_run_signature",
            "v3_benchmark_run_signature",
            "v3_l2_run_signature",
            "prospective_holdout_run_signature",
            "_benchmark_zip_snapshot_signature",
            "_benchmark_zip_snapshot_bytes",
            "_complete_zip_snapshot_signature",
            "_complete_zip_snapshot_bytes",
            "experimental_unsupported_coverage_audit",
            "experimental_unsupported_coverage_audit_summary",
            "experimental_biosynthetic_assessability",
            "experimental_biosynthetic_assessability_summary",
            "experimental_validation_audit",
            "experimental_validation_confusion",
            "experimental_validation_audit_summary",
            "experimental_validation_set_v2",
        ]:
            st.session_state.pop(stale_key, None)
        st.session_state["v31_state_schema_version"] = V31_STATE_SCHEMA_VERSION
    st.caption(
        "Evaluate whether study annotations are biosynthetically coherent by combining detected compounds, curated PlantCyc relationships, and independently generated structural and biosynthetic candidates."
    )

    with st.expander("Quick start tutorial", expanded=False):
        st.markdown(
            """
**Biosynthetic Plausibility Mapper asks one central question:** *Does each study annotation make sense in the biosynthetic context of the other compounds observed in the same study?*

The app combines four distinct information layers:

1. **Study evidence** — compounds supplied by the user and successfully matched to the Atlas.
2. **Curated biosynthesis** — PlantCyc precursor/product relationships used as the biosynthetic backbone.
3. **Candidate generation** — two independent portals: Morgan structural similarity and curated PlantCyc network connectivity.
4. **Interpretation and prioritization** — candidate ranking, experimental biosynthetic status, knowledge-base assessability, and optional benchmark analyses.

**Recommended workflow**

1. Place the generated `plantcyc_atlas_db` folder beside `app.py`.
2. Upload the study annotation table; use InChIKey whenever available.
3. Optionally enable LOTUS (or another structure database) to enlarge the searchable chemical space.
4. Choose structural-portal, biosynthetic-portal, and visualization-context settings.
5. Click **Build atlas network**.
6. Inspect study matching before interpreting the network.
7. Review candidate provenance and candidate prioritization.
8. Use **Module biosynthetic plausibility** to assess the uploaded annotations.
9. Use **Benchmark** only for method validation, not for routine experimental interpretation.
10. Export the network and analysis tables when needed.

**Important:** a candidate is a computational hypothesis, not a detected metabolite. Likewise, biosynthetic support strengthens or weakens contextual plausibility but does not establish chemical identity; MS/MS, retention behavior, standards, and other experimental evidence remain independent requirements.
            """
        )

    default_db = locate_default_database()
    plantcyc_ready, plantcyc_missing = plantcyc_database_status()

    with st.sidebar:
        st.header("1. PlantCyc knowledge base")
        with st.expander("How PlantCyc is loaded", expanded=False):
            st.markdown(
                """
The Atlas uses PlantCyc as its biosynthetic backbone.

Place the generated PlantCyc database beside `app.py` using this structure:

```text
plantcyc_atlas_db/
├── atlas_compounds.csv
├── atlas_curated_edges.csv
├── atlas_pathways.csv
├── atlas_reactions.csv
└── ...
```

The app automatically loads `atlas_compounds.csv` and
`atlas_curated_edges.csv`. No manual upload is required.
                """
            )

        if plantcyc_ready:
            st.success("PlantCyc database detected")
            st.caption(str(PLANTCYC_DB_DIR))
            if st.button(
                "Refresh knowledge-base cache",
                use_container_width=True,
                help="Use only after replacing PlantCyc or local expansion database files.",
            ):
                st.cache_data.clear()
                st.cache_resource.clear()
                reset_results()
                st.rerun()
        else:
            st.error("PlantCyc database not detected")
            st.caption(
                "Missing: " + ", ".join(plantcyc_missing)
            )

        st.header("2. Study annotations")
        with st.expander("Annotation-file requirements", expanded=False):
            st.markdown(
                """
Upload the compounds detected or annotated in your metabolomics study.

The app matches compounds in this priority order:

1. **InChIKey**
2. **LOTUS ID** (when the expansion database contains it)
3. **SMILES**
4. **Compound name**

Only one matching field is required. Extra columns such as `fold_change`,
`p_value`, `VIP`, `group`, and `abundance` are preserved as study metadata.
                """
            )
        uploaded_annotations = st.file_uploader(
            "Detected or annotated compounds",
            type=["csv", "tsv", "xlsx", "xls"],
            key="annotations",
        )

        st.header("3. Chemical expansion")
        with st.expander("What is the expansion layer?", expanded=False):
            st.markdown(
                """
PlantCyc provides the curated biosynthetic backbone. An optional chemical
database such as LOTUS expands the searchable natural-product space around
those pathways.

When enabled:

- PlantCyc compounds remain the primary biosynthetic reference.
- LOTUS compounds are added only when they are not already represented in PlantCyc.
- Structural neighbors may therefore include natural products that are not
  currently assigned to a curated PlantCyc route.
                """
            )

        enable_expansion = st.checkbox(
            "Enable chemical-expansion database",
            value=True,
        )

        expansion_source = None
        uploaded_expansion = None
        expansion_row_mode = "None"
        expansion_row_limit = None

        if enable_expansion:
            expansion_options = [
                "Bundled LOTUS database",
                "Upload expansion database",
            ]
            expansion_source = st.radio(
                "Expansion source",
                expansion_options,
                index=0 if default_db else 1,
            )
            expansion_row_mode = st.selectbox(
                "Expansion records to load",
                [
                    "25,000 — quick test",
                    "50,000 — prototype",
                    "100,000",
                    "Full database",
                ],
                index=1,
            )
            expansion_row_limit = {
                "25,000 — quick test": 25_000,
                "50,000 — prototype": 50_000,
                "100,000": 100_000,
                "Full database": None,
            }[expansion_row_mode]

            if expansion_source == "Upload expansion database":
                uploaded_expansion = st.file_uploader(
                    "Expansion compound table",
                    type=["csv", "tsv", "xlsx", "xls"],
                    key="expansion_database",
                )

        st.header("4. Pathway context")
        with st.expander("How curated pathways are used", expanded=False):
            st.markdown(
                """
Curated precursor-to-product relationships are loaded automatically from:

`plantcyc_atlas_db/atlas_curated_edges.csv`

For PlantCyc → compound matching, the Atlas resolves each endpoint in this order:

1. **InChIKey**
2. **Canonical SMILES**
3. **Explicit endpoint ID when it resolves uniquely**
4. **Conservative name/alias fallback**

**Add curated precursor/product context** expands the network along known
PlantCyc reactions around detected metabolites.
                """
            )
        enable_biosynthetic_candidates = st.checkbox(
            "Generate biosynthetic candidates from curated PlantCyc reactions",
            value=True,
            help=(
                "Independent candidate-generation portal: starts only from detected "
                "compounds and traverses curated PlantCyc precursor/product edges. "
                "Morgan similarity is not required."
            ),
        )
        biosynthetic_candidate_depth = st.slider(
            "Biosynthetic candidate depth",
            1,
            3,
            1,
            help="Maximum curated PlantCyc reaction-network distance from a detected compound.",
        )
        include_curated_context = st.checkbox(
            "Add additional curated pathway context for visualization",
            value=True,
        )
        curated_depth = st.slider("Additional curated context depth", 1, 4, 1)

        st.header("5. Structural candidate portal")
        enable_structural_candidates = st.checkbox(
            "Generate structural candidates from Morgan similarity",
            value=True,
            help=(
                "Independent candidate-generation portal: detected compounds are "
                "used as Morgan-fingerprint seeds and the Top-N neighbors above "
                "the similarity threshold are proposed."
            ),
        )
        with st.expander("How to choose these parameters", expanded=False):
            st.markdown(
                """
The Atlas now uses two independent candidate-generation portals before ranking:

- **Structural portal:** detected → Morgan similarity → Top-N candidate.
- **Biosynthetic portal:** detected → curated PlantCyc reaction network → candidate.

The final candidate universe is the **union** of both portals. A compound can therefore be
`structural`, `biosynthetic`, or `structural + biosynthetic`.

**Portal provenance is not a confidence class.** A biosynthetic-only candidate is not automatically better than a structural-only candidate; the portals determine *how a compound entered the candidate universe*. Prioritization is performed afterward using the detected study context.

- **Neighbors per detected compound** controls how many structural candidates
  are shown around each study hit.
- **Minimum Morgan similarity** controls structural strictness.
- **Mass-difference tolerance** determines whether an inferred edge receives
  a common transformation label.
- **Connect neighboring candidates** adds candidate-to-candidate similarity
  edges and may create a denser graph.
                """
            )
        neighbors_per_hit = st.slider(
            "Neighbors per detected compound", 1, 30, 8
        )
        min_similarity = st.slider(
            "Minimum Morgan similarity", 0.30, 0.95, 0.60, 0.05
        )
        transformation_tolerance = st.slider(
            "Mass-difference tolerance (Da)",
            0.005,
            0.100,
            0.040,
            0.005,
        )
        connect_neighbors = st.checkbox(
            "Connect neighboring candidates", value=False
        )
        max_neighbor_edges = st.slider(
            "Maximum candidate–candidate edges",
            0,
            500,
            100,
            20,
        )
        radius = st.selectbox("Morgan radius", [2, 3], index=0)
        n_bits = st.selectbox("Fingerprint size", [1024, 2048], index=1)

        build_clicked = st.button(
            "Build atlas network",
            type="primary",
            use_container_width=True,
        )
        if st.button("Clear results", use_container_width=True):
            reset_results()
            st.rerun()

    if not plantcyc_ready:
        st.error(
            "PlantCyc is required as the biosynthetic knowledge base. "
            "Create or copy the `plantcyc_atlas_db` folder beside app.py."
        )
        st.code(
            """Biosynthetic Plausibility Mapper/
├── app.py
└── plantcyc_atlas_db/
    ├── atlas_compounds.csv
    ├── atlas_curated_edges.csv
    ├── atlas_pathways.csv
    └── atlas_reactions.csv""",
            language="text",
        )
        st.stop()

    # -----------------------------------------------------------------
    # Load PlantCyc core knowledge base automatically.
    # -----------------------------------------------------------------
    try:
        plantcyc_compounds, curated_edges = load_plantcyc_knowledge_base(
            str(PLANTCYC_COMPOUNDS),
            str(PLANTCYC_CURATED_EDGES),
            file_signature(PLANTCYC_COMPOUNDS),
            file_signature(PLANTCYC_CURATED_EDGES),
        )
    except Exception as exc:
        st.error("The PlantCyc Atlas database could not be loaded.")
        st.exception(exc)
        st.stop()

    # -----------------------------------------------------------------
    # Load optional chemical-expansion database.
    # -----------------------------------------------------------------
    expansion_compounds = pd.DataFrame()
    expansion_label = "Disabled"

    if enable_expansion:
        try:
            if expansion_source == "Bundled LOTUS database":
                if default_db is None:
                    st.warning(
                        "No bundled LOTUS CSV was found. PlantCyc will be used "
                        "without a chemical-expansion layer."
                    )
                else:
                    expansion_compounds = load_expansion_from_path_cached(
                        str(default_db),
                        expansion_row_limit,
                        file_signature(default_db),
                    )
                    expansion_label = default_db.name
            elif uploaded_expansion is not None:
                expansion_compounds = load_compounds_from_bytes(
                    uploaded_expansion.getvalue(),
                    uploaded_expansion.name,
                    expansion_row_limit,
                )
                expansion_label = uploaded_expansion.name
            else:
                st.warning(
                    "No expansion database was uploaded. PlantCyc will be used alone."
                )
        except Exception as exc:
            st.warning(
                "The expansion database could not be loaded. "
                "PlantCyc will be used alone."
            )
            st.exception(exc)
            expansion_compounds = pd.DataFrame()
            expansion_label = "Failed to load"

    compounds = combine_compound_databases(
        plantcyc_compounds,
        expansion_compounds if not expansion_compounds.empty else None,
    )

    # Database summary
    metric1, metric2, metric3, metric4 = st.columns(4)
    metric1.metric("PlantCyc compounds", f"{len(plantcyc_compounds):,}")
    metric2.metric("Curated reactions", f"{len(curated_edges):,}")
    metric3.metric(
        "Expansion compounds",
        f"{len(expansion_compounds):,}" if not expansion_compounds.empty else "0",
    )
    metric4.metric("Combined chemical space", f"{len(compounds):,}")

    st.caption(
        "PlantCyc and the optional expansion database are cached across Streamlit reruns. "
        "Uploading a new Study annotations file does not reload these databases. "
        "RDKit structures and fingerprints are calculated only on the first Build "
        "for the current chemical space and fingerprint settings, then reused from memory."
    )

    with st.expander("Performance and generic PlantCyc structures", expanded=False):
        st.markdown(
            """
PlantCyc contains generic structures such as `[R]` groups that are useful for pathway curation but are not concrete molecules for fingerprint similarity. The Atlas now skips these before RDKit parsing and builds the PlantCyc → LOTUS lookup dictionaries only once per cached chemical space.
            """
        )

    with st.expander("Inspect loaded knowledge base", expanded=False):
        st.markdown("#### PlantCyc compounds")
        st.dataframe(
            plantcyc_compounds.head(200),
            use_container_width=True,
            hide_index=True,
        )
        st.markdown("#### PlantCyc curated edges")
        st.dataframe(
            curated_edges.head(200),
            use_container_width=True,
            hide_index=True,
        )
        if not expansion_compounds.empty:
            st.markdown(f"#### Expansion database — {expansion_label}")
            st.dataframe(
                expansion_compounds.head(200),
                use_container_width=True,
                hide_index=True,
            )

    if uploaded_annotations is None:
        st.info("Upload the study annotation table, then click **Build atlas network**.")
        annotation_template = pd.DataFrame(
            {
                "name": ["quercetin", "kaempferol"],
                "inchikey": ["", ""],
                "lotus_id": ["", ""],
                "smiles": ["", ""],
                "fold_change": [2.3, -1.4],
                "p_value": [0.002, 0.031],
                "vip": [1.9, 1.4],
            }
        )
        passive_download_button(st, 
            "Download annotation template",
            annotation_template.to_csv(index=False).encode("utf-8"),
            "annotation_template.csv",
            "text/csv",
        )
        st.stop()

    # A Build click is the only operation allowed to create/recreate the Atlas.
    # Re-clicking Build with the identical input/settings reuses the completed run.
    expansion_build_token = (
        (default_db.name, file_signature(default_db))
        if enable_expansion and expansion_source == "Bundled LOTUS database" and default_db is not None
        else (uploaded_expansion.name, hashlib.sha256(uploaded_expansion.getvalue()).hexdigest())
        if enable_expansion and uploaded_expansion is not None
        else "no_expansion"
    )
    current_atlas_build_signature = _stable_run_signature(
        uploaded_annotations.getvalue(), uploaded_annotations.name,
        expansion_build_token, expansion_row_limit,
        enable_structural_candidates, enable_biosynthetic_candidates,
        biosynthetic_candidate_depth, include_curated_context, curated_depth,
        neighbors_per_hit, min_similarity, transformation_tolerance,
        connect_neighbors, max_neighbor_edges, radius, n_bits,
        file_signature(PLANTCYC_COMPOUNDS), file_signature(PLANTCYC_CURATED_EDGES),
    )
    if (
        build_clicked
        and st.session_state.get("atlas_build_signature") == current_atlas_build_signature
        and "atlas_graph" in st.session_state
    ):
        st.info("This Atlas has already been built with the current input and settings. Reusing the stored run.")
        build_clicked = False

    if build_clicked:
        # A genuine new Build invalidates downstream results but keeps the
        # Streamlit function caches available for reuse.
        reset_results()

        try:
            annotations = load_annotations_from_bytes(
                uploaded_annotations.getvalue(),
                uploaded_annotations.name,
            )

            # ---------------------------------------------------------
            # Stage 1 — prepare ONLY the already-loaded chemical space
            # ---------------------------------------------------------
            with st.spinner(
                f"Preparing molecular fingerprints for the loaded chemical space "
                f"({len(compounds):,} records)…"
            ):
                chemistry, fingerprints = prepare_chemistry(
                    compounds.to_json(orient="split"),
                    radius,
                    n_bits,
                )

            # Match first. In the common case all study annotations are already
            # represented in the selected 25k/50k/100k expansion slice, so there
            # is no reason to scan the complete LOTUS file.
            with st.spinner("Matching study annotations…"):
                matched, unmatched = match_annotations(
                    annotations,
                    chemistry,
                )

            # ---------------------------------------------------------
            # Stage 2 — targeted full-database recovery ONLY if needed
            # ---------------------------------------------------------
            if (
                enable_expansion
                and unmatched is not None
                and not unmatched.empty
            ):
                targeted_expansion = pd.DataFrame()

                try:
                    # Reconstruct only the original unmatched annotation fields.
                    # Internal diagnostic columns added by match_annotations are
                    # harmless but excluded when possible.
                    original_cols = [
                        c for c in annotations.columns
                        if c in unmatched.columns
                    ]
                    if original_cols:
                        unresolved_annotations = unmatched[original_cols].copy()
                    else:
                        unresolved_annotations = unmatched.copy()

                    unresolved_json = unresolved_annotations.to_json(
                        orient="split"
                    )

                    with st.spinner(
                        f"{len(unmatched):,} annotation(s) remain unmatched. "
                        "Searching the full expansion database only for these records…"
                    ):
                        if (
                            expansion_source == "Bundled LOTUS database"
                            and default_db is not None
                        ):
                            targeted_expansion = (
                                load_targeted_expansion_matches_from_path(
                                    str(default_db),
                                    unresolved_json,
                                    file_signature(default_db),
                                )
                            )
                        elif (
                            expansion_source == "Upload expansion database"
                            and uploaded_expansion is not None
                        ):
                            targeted_expansion = (
                                load_targeted_expansion_matches_from_bytes(
                                    uploaded_expansion.getvalue(),
                                    uploaded_expansion.name,
                                    unresolved_json,
                                )
                            )

                except Exception as targeted_exc:
                    st.warning(
                        "Targeted recovery from the full expansion database "
                        "could not be completed. The selected expansion slice "
                        "will still be used."
                    )
                    st.exception(targeted_exc)

                if (
                    targeted_expansion is not None
                    and not targeted_expansion.empty
                ):
                    compounds_for_study = (
                        augment_compounds_with_targeted_expansion(
                            compounds,
                            targeted_expansion,
                        )
                    )

                    # Rebuild chemistry only when new records were actually added.
                    if len(compounds_for_study) != len(compounds):
                        with st.spinner(
                            "Adding recovered study compounds to the cached chemical space…"
                        ):
                            chemistry, fingerprints = prepare_chemistry(
                                compounds_for_study.to_json(
                                    orient="split"
                                ),
                                radius,
                                n_bits,
                            )
                        matched, unmatched = match_annotations(
                            annotations,
                            chemistry,
                        )

            st.session_state["atlas_valid_structure_count"] = len(
                chemistry
            )
            st.session_state["atlas_chemistry"] = chemistry
            st.session_state["atlas_fingerprints"] = fingerprints

            if matched.empty:
                st.session_state["atlas_matched"] = matched
                st.session_state["atlas_unmatched"] = unmatched
                st.error(
                    "No annotation matched a valid structure in the loaded database. "
                    "Try loading more LOTUS records or check identifiers."
                )
            else:
                # -----------------------------------------------------
                # Stage 3 — network construction
                # -----------------------------------------------------
                with st.spinner(
                    f"Building Atlas network from {len(matched):,} matched "
                    f"study compound(s)…"
                ):
                    graph, nodes, edges, resolved = build_atlas_network(
                        chemistry=chemistry,
                        fingerprints=fingerprints,
                        matched=matched,
                        curated_edges=curated_edges,
                        neighbors_per_hit=neighbors_per_hit,
                        min_similarity=min_similarity,
                        transformation_tolerance=transformation_tolerance,
                        connect_neighbors=connect_neighbors,
                        max_neighbor_edges=max_neighbor_edges,
                        include_curated_context=include_curated_context,
                        curated_depth=curated_depth,
                        enable_structural_candidates=enable_structural_candidates,
                        enable_biosynthetic_candidates=enable_biosynthetic_candidates,
                        biosynthetic_candidate_depth=biosynthetic_candidate_depth,
                    )

                # -----------------------------------------------------
                # Stage 4 — prioritization
                # -----------------------------------------------------
                with st.spinner(
                    "Prioritizing candidate universe against detected biosynthetic context…"
                ):
                    nodes, candidate_prioritization = (
                        prioritize_candidate_universe(
                            nodes=nodes,
                            matched=matched,
                            chemistry=chemistry,
                            fingerprints=fingerprints,
                            resolved_edges=resolved,
                        )
                    )

                    if not candidate_prioritization.empty:
                        ranking_by_id = (
                            candidate_prioritization.set_index(
                                "record_id"
                            )
                        )
                        for node_id in graph.nodes:
                            if str(node_id) not in ranking_by_id.index:
                                continue

                            rank_row = ranking_by_id.loc[
                                str(node_id)
                            ]

                            for field in [
                                "candidate_priority_score",
                                "candidate_priority_v3_score",
                                "candidate_priority_rank",
                                "candidate_priority_percentile",
                                "priority_reaction_score",
                                "priority_pathway_score",
                                "priority_network_score",
                                "priority_global_context_coherence",
                                "priority_structural_score",
                                "priority_direct_detected_anchor_count",
                                "priority_shared_pathway_count",
                                "priority_shortest_curated_distance",
                                "priority_context_supported_fraction",
                                "candidate_priority_rule",
                            ]:
                                value = rank_row.get(field, "")
                                if isinstance(value, np.generic):
                                    value = value.item()
                                if (
                                    isinstance(value, float)
                                    and np.isnan(value)
                                ):
                                    value = ""
                                graph.nodes[node_id][field] = value

                # Expand detected observations only after all chemical-level scoring
                # is complete. This preserves every GNPS/MZmine feature as its own
                # red node without changing the biosynthetic engine or benchmark.
                graph, nodes, edges = expand_detected_features_in_graph(
                    graph=graph,
                    matched=matched,
                )

                st.session_state["atlas_graph"] = graph
                st.session_state["atlas_nodes"] = nodes
                st.session_state[
                    "candidate_prioritization"
                ] = candidate_prioritization
                st.session_state["atlas_edges"] = edges
                st.session_state["atlas_matched"] = matched
                st.session_state["atlas_unmatched"] = unmatched
                st.session_state["atlas_resolved"] = resolved
                st.session_state[
                    "atlas_build_signature"
                ] = current_atlas_build_signature

                st.success("Atlas network generated.")

        except Exception as exc:
            st.error("The atlas network could not be generated.")
            st.exception(exc)

    if "atlas_graph" not in st.session_state:
        if "atlas_unmatched" in st.session_state and not st.session_state["atlas_unmatched"].empty:
            with st.expander("Unmatched annotations", expanded=True):
                st.dataframe(st.session_state["atlas_unmatched"], use_container_width=True, hide_index=True)
        st.stop()

    graph: nx.DiGraph = st.session_state["atlas_graph"]
    nodes: pd.DataFrame = st.session_state["atlas_nodes"]
    edges: pd.DataFrame = st.session_state["atlas_edges"]
    matched: pd.DataFrame = st.session_state["atlas_matched"]
    unmatched: pd.DataFrame = st.session_state["atlas_unmatched"]
    resolved: pd.DataFrame = st.session_state["atlas_resolved"]
    candidate_prioritization: pd.DataFrame = st.session_state.get(
        "candidate_prioritization", pd.DataFrame()
    )

    # Recover chemistry/fingerprints from the session. Older sessions created
    # before this persistence fix are rebuilt transparently from the same
    # chemical search space.
    chemistry = st.session_state.get("atlas_chemistry")
    fingerprints = st.session_state.get("atlas_fingerprints")
    if chemistry is None or fingerprints is None:
        with st.spinner("Restoring cached chemical search space…"):
            chemistry, fingerprints = prepare_chemistry(
                compounds.to_json(orient="split"), radius, n_bits
            )
        st.session_state["atlas_chemistry"] = chemistry
        st.session_state["atlas_fingerprints"] = fingerprints
        st.session_state["atlas_valid_structure_count"] = len(chemistry)

    st.divider()

    with st.expander("How to interpret the generated atlas", expanded=False):
        st.markdown(
            """
### Node types

- **Red diamond — Detected in study:** largest node, thick border, fully opaque, and always labelled.
- **Green box — Curated pathway compound:** medium node representing PlantCyc biosynthetic context.
- **Translucent blue circle — Candidate:** proposed by structural similarity, curated biosynthetic connectivity, or both; labels are hidden by default.
- **Translucent gray node — Orphan or unassigned compound:** lowest visual emphasis and hidden by default.

### Edge types

- **Solid green arrow — Curated reaction:** a directional precursor-to-product relationship resolved from the local PlantCyc knowledge base.
- **Dashed gray edge — Inferred relationship:** structural similarity combined with a recognized or unrecognized mass difference.
- **Dotted light-gray edge — Neighborhood relationship:** structural similarity between two candidate compounds.

### Important limitation

A candidate node indicates that the compound was **proposed by at least one candidate-generation portal**; it does not mean that the compound occurs in the sample. Candidate generation and biosynthetic prioritization are hypothesis-generating steps. Experimental identification still depends on independent analytical evidence such as accurate mass, isotope pattern, retention behavior, MS/MS, and—when required—comparison with an authentic standard.
            """
        )

    summary1, summary2, summary3, summary4 = st.columns(4)
    summary1.metric("Matched study compounds", f"{len(matched):,}")
    summary2.metric("Network nodes", f"{graph.number_of_nodes():,}")
    summary3.metric("Network edges", f"{graph.number_of_edges():,}")
    summary4.metric("Resolved curated reactions", f"{len(resolved):,}")

    if not resolved.empty and {
        "source_match_method", "target_match_method"
    }.issubset(resolved.columns):
        with st.expander("Curated pathway matching diagnostics", expanded=False):
            source_counts = (
                resolved["source_match_method"]
                .fillna("unresolved")
                .astype(str)
                .value_counts()
                .rename_axis("match_method")
                .reset_index(name="source_endpoints")
            )
            target_counts = (
                resolved["target_match_method"]
                .fillna("unresolved")
                .astype(str)
                .value_counts()
                .rename_axis("match_method")
                .reset_index(name="target_endpoints")
            )
            diagnostics = source_counts.merge(
                target_counts, on="match_method", how="outer"
            ).fillna(0)
            st.dataframe(diagnostics, use_container_width=True, hide_index=True)
            st.caption(
                "InChIKey and canonical-SMILES matches are preferred because "
                "PlantCyc and LOTUS compound names may differ."
            )

    controls1, controls2, controls3, controls4 = st.columns([1.2, 1.2, 1, 1])
    with controls1:
        view_mode = st.selectbox(
            "View",
            ["Pathway view", "Neighborhood view"],
            index=0,
        )
    with controls2:
        grouping = st.selectbox(
            "Group nodes by",
            ["Pathway", "Class", "Superclass"],
            index=0,
        )
    with controls3:
        edge_label_mode = st.selectbox(
            "Edge labels",
            [
                "None",
                "Reaction",
                "Enzyme",
                "Pathway",
                "EC number",
                "Reaction + enzyme",
                "Enzyme + EC",
            ],
            index=0,
        )
    with controls4:
        physics_enabled = st.checkbox("Enable physics", value=True)

    with st.expander("Display layers and labels", expanded=True):
        layer1, layer2, layer3, layer4 = st.columns(4)
        with layer1:
            show_detected = st.checkbox(
                "◆ Detected in study",
                value=True,
                key="show_detected_nodes",
            )
        with layer2:
            show_curated = st.checkbox(
                "■ Curated pathway context",
                value=True,
                key="show_curated_nodes",
            )
        with layer3:
            show_candidates = st.checkbox(
                "● Candidate (structural / biosynthetic)",
                value=True,
                key="show_candidate_nodes",
            )
        with layer4:
            show_orphans = st.checkbox(
                "○ Orphan compounds",
                value=False,
                key="show_orphan_nodes",
            )

        label1, label2, label3 = st.columns(3)
        with label1:
            show_curated_labels = st.checkbox(
                "Show curated labels",
                value=view_mode == "Pathway view",
                key="show_curated_labels",
            )
        with label2:
            show_candidate_labels = st.checkbox(
                "Show candidate labels",
                value=False,
                key="show_candidate_labels",
            )
        with label3:
            show_orphan_labels = st.checkbox(
                "Show orphan labels",
                value=False,
                key="show_orphan_labels",
            )

        st.caption(
            "Detected in study nodes are always labelled. Candidate labels are hidden "
            "by default to keep dense networks readable; all node details remain "
            "available on hover."
        )

    with st.expander("Pathway view vs. Neighborhood view", expanded=False):
        st.markdown(
            """
**Pathway view**

- Uses a left-to-right hierarchical arrangement.
- Emphasizes precursor-to-product direction.
- Is most informative when curated pathway edges are available.
- Helps identify pathway gaps, branches, and detected positions.

**Neighborhood view**

- Uses a force-directed arrangement.
- Emphasizes structural proximity and local connectivity.
- Is useful for exploring plausible analogues, derivatives, and related chemical space.

The physical distance between nodes is a visualization property and should not be interpreted as an exact biosynthetic or statistical distance.
            """
        )

    display_graph = filter_graph_roles(
        graph,
        show_detected=show_detected,
        show_curated=show_curated,
        show_candidates=show_candidates,
        show_orphans=show_orphans,
    )

    current_html_signature = (
        id(graph), view_mode, grouping, edge_label_mode, physics_enabled,
        show_detected, show_curated, show_candidates, show_orphans,
        show_curated_labels, show_candidate_labels, show_orphan_labels,
    )
    if (
        st.session_state.get("atlas_html_signature") == current_html_signature
        and "atlas_html" in st.session_state
    ):
        html = st.session_state["atlas_html"]
    else:
        html = network_html(
            display_graph,
            view_mode,
            grouping,
            edge_label_mode,
            physics_enabled,
            show_curated_labels=show_curated_labels,
            show_candidate_labels=show_candidate_labels,
            show_orphan_labels=show_orphan_labels,
        )
        st.session_state["atlas_html"] = html
        st.session_state["atlas_html_signature"] = current_html_signature

    st.subheader(view_mode)
    display1, display2, display3 = st.columns(3)
    display1.metric("Visible nodes", f"{display_graph.number_of_nodes():,}")
    display2.metric("Visible edges", f"{display_graph.number_of_edges():,}")
    display3.metric(
        "Detected visible",
        f"{sum(bool(d.get('detected', False)) for _, d in display_graph.nodes(data=True)):,}",
    )

    st.caption(
        "◆ Red diamonds = detected compounds; ■ green boxes = curated PlantCyc context; "
        "● translucent blue circles = candidates (structural and/or biosynthetic); ○ gray nodes = orphans. "
        "The legend is also displayed inside the network."
    )
    components.html(html, height=810, scrolling=False)

    tabs = st.tabs(
        [
            "Study matches",
            "Candidate nodes",
            "Edges",
            "Database diagnostics",
            "Export",
            "Module biosynthetic plausibility",
            "Benchmark",
        ]
    )

    with tabs[0]:
        with st.expander("How to interpret study matching", expanded=False):
            st.markdown(
                """
**Matched compounds** were linked to valid molecular structures in the loaded database.

**Unmatched annotations** may result from:

- spelling or naming differences;
- absent stereochemical information;
- incomplete or incorrect identifiers;
- compounds outside the loaded database section;
- annotations without a valid reference structure.

Review unmatched entries before concluding that a compound is absent from the atlas.
                """
            )
        st.markdown("#### Matched compounds")
        st.dataframe(matched, use_container_width=True, hide_index=True)
        if not unmatched.empty:
            st.markdown("#### Unmatched annotations")
            st.dataframe(unmatched, use_container_width=True, hide_index=True)

    with tabs[1]:
        with st.expander("How to interpret candidate nodes", expanded=False):
            st.markdown(
                """
Candidate nodes are generated through two independent evidence portals **before ranking**:

1. **Structural:** detected → Morgan similarity → candidate.
2. **Biosynthetic:** detected → curated PlantCyc reaction network → candidate.

The displayed candidate space is their union. This means a biosynthetically connected
compound can be proposed even when it is not among the Top-N structural neighbors.

Key fields:

- **role** — detected, curated, candidate, or orphan.
- **candidate_origin** — structural, biosynthetic, or structural + biosynthetic.
- **structural_candidate / biosynthetic_candidate** — explicit portal flags.
- **similarity_to_hit / nearest_hit** — structural-portal evidence.
- **biosynthetic_depth** — shortest curated reaction-network distance from a detected seed.
- **biosynthetic_seed_ids** — detected compounds that generated the biosynthetic candidate.
- **candidate_priority_rank / candidate_priority_score** — post-generation biosynthetic priority.
- **priority_reaction_score / priority_pathway_score / priority_network_score** — interpretable evidence components.
- **priority_global_context_coherence** — support distributed across the complete detected context.
- **priority_structural_score** — actual best Morgan similarity to a detected compound, independent of candidate origin.
- **priority_direct_detected_anchor_count** — number of detected compounds connected by direct curated reactions.
- **class / superclass / pathway** — descriptive classification context.
- **exact_mass / formula** — useful for searching experimental LC–MS features.

Structural similarity and curated biosynthetic accessibility are independent evidence types;
neither by itself proves experimental identity.
                """
            )
        candidate_nodes_only = nodes.loc[nodes["role"].eq("candidate")].copy()
        structural_only_n = int(
            ((candidate_nodes_only["structural_candidate"] == True)
             & (candidate_nodes_only["biosynthetic_candidate"] == False)).sum()
        ) if not candidate_nodes_only.empty else 0
        biosynthetic_only_n = int(
            ((candidate_nodes_only["structural_candidate"] == False)
             & (candidate_nodes_only["biosynthetic_candidate"] == True)).sum()
        ) if not candidate_nodes_only.empty else 0
        dual_n = int(
            ((candidate_nodes_only["structural_candidate"] == True)
             & (candidate_nodes_only["biosynthetic_candidate"] == True)).sum()
        ) if not candidate_nodes_only.empty else 0
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Candidate union", f"{len(candidate_nodes_only):,}")
        c2.metric("Structural only", f"{structural_only_n:,}")
        c3.metric("Biosynthetic only", f"{biosynthetic_only_n:,}")
        c4.metric("Both portals", f"{dual_n:,}")

        st.markdown("#### Candidate prioritization")
        st.caption(
            "Ranking is calculated only after the structural and biosynthetic candidate portals are united. "
            "It uses the frozen v3.1 evidence family against the detected study context and does not use "
            "holdout identities or expected compounds. A biosynthetic-only candidate is still assigned its "
            "actual Morgan similarity for supporting evidence; generation-portal similarity = 0 is not treated "
            "as negative evidence."
        )

        if candidate_prioritization.empty:
            candidate_table = candidate_nodes_only.sort_values(
                ["biosynthetic_candidate", "similarity_to_hit"],
                ascending=[False, False],
            )
            st.info("Candidate prioritization is not available for this saved session. Rebuild the atlas network once.")
        else:
            p1, p2, p3, p4 = st.columns(4)
            p1.metric("Ranked candidates", f"{len(candidate_prioritization):,}")
            top20 = candidate_prioritization.head(20)
            p2.metric(
                "Top-20 biosynthetic portal",
                f"{int(top20['biosynthetic_candidate'].sum()):,}/20" if len(top20) else "0/20",
            )
            p3.metric(
                "Top-20 direct anchors",
                f"{int(top20['priority_direct_detected_anchor_count'].gt(0).sum()):,}/20" if len(top20) else "0/20",
            )
            p4.metric(
                "Top score",
                f"{float(candidate_prioritization['candidate_priority_score'].max()):.3f}",
            )

            candidate_table = candidate_prioritization.copy()
            passive_download_button(st, 
                "Download candidate prioritization CSV",
                candidate_table.to_csv(index=False).encode("utf-8"),
                "plant_atlas_candidate_prioritization.csv",
                "text/csv",
                use_container_width=True,
            )

        st.dataframe(candidate_table, use_container_width=True, hide_index=True)

    with tabs[2]:
        with st.expander("How to interpret network edges", expanded=False):
            st.markdown(
                """
- **curated** edges come from the uploaded biosynthetic reaction table.
- **inferred** edges connect detected compounds to structurally similar candidates.
- **neighborhood** edges connect related candidates to one another.
- **relationship / reaction** describes a curated reaction or a mass-difference hypothesis.
- **reaction_id** stores the PlantCyc reaction identifier when available.
- **enzyme** and **ec_numbers** provide catalytic context.
- **pathway** and **pathway_id** identify the curated route.
- **source_database** preserves provenance (for example PlantCyc or Biosynthetic Engine).
- **similarity** and **confidence** indicate the strength of structural or curated support.
- **mass_delta** is the absolute exact-mass difference between connected compounds.

An inferred transformation label should be treated as a hypothesis because different elemental changes can produce similar nominal or exact mass differences.
                """
            )
        if edges.empty:
            st.info("No edges were generated with the current filters.")
        else:
            st.dataframe(edges, use_container_width=True, hide_index=True)

    with tabs[3]:
        with st.expander("What database diagnostics mean", expanded=False):
            st.markdown(
                """
Diagnostics show how much useful information is available in the selected database.

- A record without a valid **SMILES** cannot be used for fingerprint similarity.
- Missing **class**, **superclass**, or **pathway** values reduce biological organization but do not prevent structural matching.
- Missing identifiers may reduce exact annotation matching.
- A large number of invalid structures may indicate formatting problems or unsupported molecular representations.
                """
            )
        diagnostic_rows = [
            {
                "Field": column,
                "Non-empty records": nonempty_count(compounds, column),
            }
            for column in CORE_COLUMNS
        ]
        if "database_origin" in compounds.columns:
            origin_counts = (
                compounds["database_origin"]
                .fillna("Unknown")
                .astype(str)
                .value_counts()
                .rename_axis("Database origin")
                .reset_index(name="Records")
            )
            st.markdown("##### Chemical-space composition")
            st.dataframe(
                origin_counts,
                use_container_width=True,
                hide_index=True,
            )
        st.dataframe(pd.DataFrame(diagnostic_rows), use_container_width=True, hide_index=True)

        if "classification_source" in compounds.columns:
            with st.expander("Chemical classification provenance", expanded=False):
                classification_diag = pd.DataFrame(
                    {
                        "Metric": [
                            "Records with class",
                            "Records with superclass",
                            "PlantCyc TYPES-derived class",
                            "Atlas heuristic superclass",
                        ],
                        "Records": [
                            nonempty_count(compounds, "class"),
                            nonempty_count(compounds, "superclass"),
                            int(
                                compounds["classification_source"]
                                .fillna("")
                                .astype(str)
                                .str.contains("PlantCyc TYPES", regex=False)
                                .sum()
                            ),
                            int(
                                compounds["classification_source"]
                                .fillna("")
                                .astype(str)
                                .str.contains("Atlas heuristic", regex=False)
                                .sum()
                            ),
                        ],
                    }
                )
                st.dataframe(
                    classification_diag,
                    use_container_width=True,
                    hide_index=True,
                )
                st.caption(
                    "PlantCyc TYPES-derived classes are direct ontology-parent labels. "
                    "Broad superclasses marked as Atlas heuristic are convenience "
                    "assignments and are not original PlantCyc superclass fields."
                )
        valid_structure_count = st.session_state.get("atlas_valid_structure_count")
        if valid_structure_count is None:
            st.caption(
                "Missing/invalid structure counts will be available after the first "
                "Build atlas network run; diagnostics do not trigger chemistry processing."
            )
        else:
            invalid_structures = len(compounds) - int(valid_structure_count)
            st.metric("Missing or invalid SMILES", f"{invalid_structures:,}")

    with tabs[4]:
        with st.expander("Which export format should I use?", expanded=False):
            st.markdown(
                """
- **Nodes CSV:** compound attributes, roles, similarity values, and pathway metadata.
- **Edges CSV:** reaction, transformation, similarity, confidence, and mass-difference information.
- **GraphML:** recommended for editing and advanced visualization in Cytoscape or Gephi. It now carries node roles, pathway memberships, database origin, reaction IDs, enzymes, EC numbers, pathway IDs, evidence, and provenance.
- **Interactive HTML:** standalone network that can be opened in a web browser.
- **Cytoscape style:** a VizMap XML preset encoding the Atlas visual hierarchy (detected, curated, candidate, orphan; curated/inferred/neighborhood edges).
- **Curated-edge template:** starting format for adding known biosynthetic reactions to future analyses.
                """
            )
        with st.expander("Cytoscape styling columns", expanded=False):
            st.markdown(
                """
**Node columns useful for Style Mapping**

- `role` → detected / curated / candidate / orphan
- `detected` → experimental overlay
- `database_origin` → PlantCyc / expansion database
- `class`, `superclass`
- `plantcyc_types`, `classification_source`
- `pathway_names`, `pathway_ids`, `pathway_count`
- `similarity_to_hit`
- `nearest_hit`
- `formula`, `exact_mass`, `inchikey`, `smiles`
- `plantcyc_id`, `lotus_id`

**Edge columns useful for Style Mapping**

- `edge_type` → curated / inferred / neighborhood
- `reaction`, `reaction_id`
- `enzyme`, `ec_numbers`
- `pathway`, `pathway_id`
- `source_database`
- `evidence`, `edge_basis`, `citations`
- `confidence`, `similarity`, `mass_delta`

In Cytoscape, these columns can be used for discrete, continuous, or
passthrough visual mappings without modifying the graph structure.
                """
            )

        export1, export2, export3, export4, export5 = st.columns(5)
        passive_download_button(export1, 
            "Nodes CSV",
            nodes.to_csv(index=False).encode("utf-8"),
            "plant_atlas_nodes.csv",
            "text/csv",
            use_container_width=True,
        )
        passive_download_button(export2, 
            "Edges CSV",
            edges.to_csv(index=False).encode("utf-8"),
            "plant_atlas_edges.csv",
            "text/csv",
            use_container_width=True,
        )
        passive_download_button(export3, 
            "GraphML",
            graphml_bytes(graph),
            "plant_atlas_network.graphml",
            "application/xml",
            use_container_width=True,
        )
        passive_download_button(export4, 
            "Interactive HTML",
            html.encode("utf-8"),
            "plant_atlas_network.html",
            "text/html",
            use_container_width=True,
        )
        passive_download_button(export5, 
            "Cytoscape style",
            cytoscape_style_xml(),
            "plant_atlas_cytoscape_style.xml",
            "application/xml",
            use_container_width=True,
        )

        pathway_template = pd.DataFrame(
            {
                "source": ["naringenin"],
                "target": ["apigenin"],
                "reaction": ["flavone formation"],
                "enzyme": ["flavone synthase"],
                "pathway": ["flavone biosynthesis"],
                "evidence": ["curated literature"],
                "confidence": [1.0],
                "directed": [True],
            }
        )
        passive_download_button(st, 
            "Curated-edge template",
            pathway_template.to_csv(index=False).encode("utf-8"),
            "pathway_edges_template.csv",
            "text/csv",
        )



        st.caption(
            "The complete ZIP is assembled after the experimental plausibility "
            "and Benchmark sections are evaluated, so all results available in "
            "the current session can be included."
        )


    with tabs[5]:
        st.markdown("#### Experimental biosynthetic assessment")
        st.caption(
            "Global question: Does each experimental annotation/identification "
            "make sense in the biosynthetic context of the compounds observed "
            "in this study? The frozen Engine v3.1 is translated into four "
            "experimental interpretation states."
        )

        with st.expander("How the four experimental states are assigned", expanded=False):
            st.markdown(
                """
The experimental output is **not a simple database ranking**. Each annotation is
interpreted against the relevant curated context recovered among the compounds detected in the study.

The categorical status and **Biosynthetic assessability** answer different questions. Status describes the support recovered by the current analysis; assessability describes whether the knowledge base contains enough curated information for that status to be biologically interpretable. In particular, an unsupported result that is **Not assessable** must not be treated as evidence that the annotation is chemically wrong.

### Biosynthetically supported

Assigned when the frozen v3.1 score is high, there is a strong curated anchor
(reaction or pathway support), and support extends broadly across the observed
context.

### Plausible

Meaningful biosynthetic support exists, but it is not broad or strong enough to
call the annotation biosynthetically supported.

### Ambiguous

Used when the evidence is **conflicting**, rather than merely intermediate.
Examples include:

- strong support from one local reaction but poor agreement with the global context;
- strong structural similarity without sufficient curated biosynthetic support;
- large disagreement among reaction, pathway, network, and global-context evidence.

This category means that biosynthetic information alone does not confidently
resolve the annotation.

### Biosynthetically unsupported / suspicious

The current PlantCyc + study context provides little or no biosynthetic support.
This is a **review flag**, not proof that the MS annotation is chemically wrong.
The relevant pathway can be missing, incompletely curated, organism-specific, or
absent from the knowledge base.

`class`, `superclass`, and `PlantCyc TYPES` remain descriptive only and do not
contribute to the score.
                """
            )

        with st.expander("Step-by-step interpretation of experimental v3.1", expanded=False):
            st.markdown(
                """
**Step 1 — Detected in study**

These are the compounds supplied in the uploaded annotation table and successfully
matched to the Atlas database. Their presence comes from the study; the Atlas does
not infer that they were experimentally detected.

**Step 2 — Curated reaction support**

The Atlas asks whether each annotation participates in curated PlantCyc reactions
and whether any directly connected precursor/product is also present in the study.

**Step 3 — Pathway context**

The Atlas asks whether other detected compounds occupy the same curated pathways.
This is contextual support, not proof that all compounds belong to one linear route.

**Step 4 — Module context**

For experimental samples, the Atlas identifies the candidate-specific biosynthetic module among the observed compounds using curated reactions, shared pathways, and short curated-network distances. Unrelated pathways present in the same sample do not automatically penalize one another.

**Step 5 — Structural context**

Morgan/Tanimoto similarity is retained as supporting information. Structural
similarity can help, but it does not define biosynthetic relatedness.

**Step 6 — Classification metadata**

`class`, `superclass`, and `PlantCyc TYPES` are displayed and exported for
interpretation only. Different biosynthetic neighbors may legitimately belong to
different chemical classes.
                """
            )

        # Experimental assessment is persistent: once calculated for the current
        # Atlas, ordinary Streamlit reruns (including downloads) only read it.
        plausibility_chemistry = chemistry
        plausibility_fingerprints = fingerprints
        if (
            "experimental_v31_results" in st.session_state
            and "experimental_v31_summary" in st.session_state
        ):
            plausibility_results = st.session_state["experimental_v31_results"]
            plausibility_summary = st.session_state["experimental_v31_summary"]
        else:
            with st.spinner("Assessing biosynthetic coherence of study annotations…"):
                plausibility_results, plausibility_summary = biosynthetic_plausibility_assessment(
                    matched,
                    plausibility_chemistry,
                    plausibility_fingerprints,
                    resolved,
                )
            st.session_state["experimental_v31_results"] = plausibility_results
            st.session_state["experimental_v31_summary"] = plausibility_summary

        if plausibility_results.empty:
            st.info("No matched study compounds are available for plausibility assessment.")
        else:
            p1, p2, p3, p4 = st.columns(4)
            p1.metric(
                "Biosynthetically supported",
                plausibility_summary["biosynthetically_supported"],
            )
            p2.metric(
                "Plausible",
                plausibility_summary["plausible"],
            )
            p3.metric(
                "Ambiguous",
                plausibility_summary["ambiguous"],
            )
            p4.metric(
                "Unsupported / suspicious",
                plausibility_summary["unsupported_suspicious"],
            )

            q1, q2, q3 = st.columns(3)
            q1.metric(
                "Supported + plausible",
                f"{plausibility_summary['supported_or_plausible_fraction']:.1%}",
            )
            q2.metric(
                "Needs review",
                f"{plausibility_summary['review_flag_fraction']:.1%}",
            )
            q3.metric(
                "Mean module score",
                f"{plausibility_summary['mean_module_score']:.3f}",
            )

            r1, r2, r3 = st.columns(3)
            r1.metric(
                "Normalized/alias matches",
                plausibility_summary.get("normalized_or_alias_matches", 0),
            )
            r2.metric(
                "Mean module coherence",
                f"{plausibility_summary.get('mean_module_context_coherence', 0.0):.3f}",
            )
            if "validation_exact_agreement" in plausibility_summary:
                r3.metric(
                    "Expected-state agreement",
                    f"{plausibility_summary['validation_exact_agreement']:.1%}",
                )
            else:
                r3.metric(
                    "Expected-state agreement",
                    "n/a",
                )

            with st.expander("Why Module Context Coherence is used experimentally", expanded=False):
                st.markdown(
                    """
A real plant sample can contain several independent biosynthetic systems at the
same time: flavonoids, terpenoids, alkaloids, amino-acid derivatives, lipids, and
others.

Therefore an annotation should **not** be penalized because it fails to explain
every other metabolite in the sample.

For experimental assessment, the Atlas now identifies the candidate's observed
biosynthetic module from:

- direct curated PlantCyc reaction links;
- shared curated pathway membership;
- short curated-network connections (up to three steps).

The original whole-study `global_context_coherence` and frozen v3.1 score remain
in the export for auditing, but the experimental status is based on
`module_context_coherence`.

Before module construction, the experimental layer also reconciles equivalent
PlantCyc/Atlas frames by exact InChIKey, canonical SMILES, charge-normalized
SMILES, stereochemistry-insensitive parent structure, and conservative aliases.
This prevents one chemical entity from being split across multiple database
record IDs.

A stereochemistry-insensitive reconciliation is explicitly flagged and the
diagnostic distinguishes **unspecified tetrahedral stereochemistry** from
**unspecified double-bond geometry** (or both). It restores biosynthetic
connectivity but does **not** claim that the experimental data established the
specific PlantCyc stereochemical assignment.

The four status thresholds remain **provisional** while this experimental
validation phase is being completed.
                    """
                )

            if all(k in st.session_state for k in [
                "experimental_v31_diagnostics", "experimental_v31_review",
                "experimental_v31_module_evidence", "experimental_identity_reconciliation",
            ]):
                experimental_diagnostics = st.session_state["experimental_v31_diagnostics"]
                experimental_review = st.session_state["experimental_v31_review"]
                experimental_module_evidence = st.session_state["experimental_v31_module_evidence"]
                experimental_identity_reconciliation = st.session_state["experimental_identity_reconciliation"]
            else:
                experimental_diagnostics, experimental_review = experimental_plausibility_diagnostics(
                    plausibility_results
                )
                experimental_module_evidence = experimental_module_evidence_table(plausibility_results)
                _, experimental_identity_reconciliation = build_experimental_identity_reconciliation(
                    chemistry=plausibility_chemistry,
                    resolved_edges=resolved,
                    detected_ids=matched["record_id"].astype(str).tolist(),
                )
                st.session_state["experimental_v31_diagnostics"] = experimental_diagnostics
                st.session_state["experimental_v31_review"] = experimental_review
                st.session_state["experimental_identity_reconciliation"] = experimental_identity_reconciliation
                st.session_state["experimental_v31_module_evidence"] = experimental_module_evidence

            # ==============================================================
            # Unsupported cases — Coverage Audit
            # ==============================================================
            if all(k in st.session_state for k in [
                "experimental_unsupported_coverage_audit",
                "experimental_unsupported_coverage_audit_summary",
            ]):
                unsupported_coverage_audit = st.session_state["experimental_unsupported_coverage_audit"]
                unsupported_coverage_summary = st.session_state["experimental_unsupported_coverage_audit_summary"]
            else:
                unsupported_coverage_audit, unsupported_coverage_summary = (
                    experimental_unsupported_coverage_audit(
                        results=plausibility_results, matched=matched,
                        chemistry=plausibility_chemistry, plantcyc_reference=plantcyc_compounds,
                        curated_edges=curated_edges, identity_reconciliation=experimental_identity_reconciliation,
                        module_distance_cutoff=3,
                    )
                )
                st.session_state["experimental_unsupported_coverage_audit"] = unsupported_coverage_audit
                st.session_state["experimental_unsupported_coverage_audit_summary"] = unsupported_coverage_summary

            # ==============================================================
            # Biosynthetic assessability — orthogonal knowledge-coverage layer
            # ==============================================================
            if all(k in st.session_state for k in [
                "experimental_biosynthetic_assessability",
                "experimental_biosynthetic_assessability_summary",
            ]):
                biosynthetic_assessability = st.session_state["experimental_biosynthetic_assessability"]
                biosynthetic_assessability_summary = st.session_state["experimental_biosynthetic_assessability_summary"]
                plausibility_results = st.session_state["experimental_v31_results"]
            else:
                plausibility_results, biosynthetic_assessability, biosynthetic_assessability_summary = (
                    experimental_biosynthetic_assessability(
                        results=plausibility_results, unsupported_coverage_audit=unsupported_coverage_audit,
                    )
                )
                st.session_state["experimental_v31_results"] = plausibility_results
                st.session_state["experimental_biosynthetic_assessability"] = biosynthetic_assessability
                st.session_state["experimental_biosynthetic_assessability_summary"] = biosynthetic_assessability_summary

            st.divider()
            st.markdown("##### Biosynthetic assessability")
            st.caption(
                "Orthogonal knowledge-coverage layer derived from the Coverage Audit. "
                "It indicates whether PlantCyc/Atlas contains enough curated information "
                "to interpret the biosynthetic result. It does not change the continuous "
                "score or the experimental status."
            )
            b1, b2, b3 = st.columns(3)
            b1.metric(
                "Assessable",
                biosynthetic_assessability_summary.get("assessable", 0),
            )
            b2.metric(
                "Partially assessable",
                biosynthetic_assessability_summary.get("partially_assessable", 0),
            )
            b3.metric(
                "Not assessable",
                biosynthetic_assessability_summary.get("not_assessable", 0),
            )

            with st.expander("How Biosynthetic assessability is defined", expanded=False):
                st.markdown(
                    """
**Assessable**  
The current PlantCyc/Atlas knowledge base contains sufficient curated network
information to interpret the result. This includes compounds with an observed
biosynthetic module and audit-C cases where curated network context exists but
no other detected compound lies within the frozen module cutoff.

**Partially assessable**  
Some identity or network information exists, but curated-network coverage is
incomplete (audit B) or an integration inconsistency requires review (audit D).

**Not assessable**  
No conservative identity-equivalent PlantCyc representation was found (audit A).
Absence of biosynthetic support in this category must **not** be interpreted as
evidence against the chemical annotation.

Assessability is independent of **Biosynthetically supported / Plausible /
Ambiguous / Biosynthetically unsupported or suspicious**. The existing score and
status are preserved unchanged.
                    """
                )

            st.dataframe(
                biosynthetic_assessability,
                use_container_width=True,
                hide_index=True,
            )
            passive_download_button(st, 
                "Download biosynthetic assessability",
                biosynthetic_assessability.to_csv(index=False).encode("utf-8"),
                "plant_atlas_biosynthetic_assessability.csv",
                "text/csv",
                use_container_width=True,
            )

            if not unsupported_coverage_audit.empty:
                st.divider()
                st.markdown("##### Unsupported cases — Coverage Audit")
                st.caption(
                    "Diagnostic only: explains why compounds with module_size = 0 "
                    "lack study-level biosynthetic support. This audit does not "
                    "change Engine v3.1, identity reconciliation, direct-anchor "
                    "rules, scores, thresholds, or experimental states."
                )

                a1, a2, a3, a4, a5 = st.columns(5)
                a1.metric(
                    "No module support",
                    unsupported_coverage_summary.get(
                        "compounds_without_module_support", 0
                    ),
                )
                a2.metric(
                    "Not in PlantCyc",
                    unsupported_coverage_summary.get(
                        "not_represented_in_plantcyc", 0
                    ),
                )
                a3.metric(
                    "PlantCyc but isolated",
                    unsupported_coverage_summary.get(
                        "plantcyc_without_curated_network_context", 0
                    ),
                )
                a4.metric(
                    "No observed context",
                    unsupported_coverage_summary.get(
                        "curated_context_absent_from_study_context", 0
                    ),
                )
                a5.metric(
                    "Reconciliation review",
                    unsupported_coverage_summary.get(
                        "potential_identity_reconciliation_gap", 0
                    ),
                )

                with st.expander(
                    "How the coverage-audit outcomes are defined",
                    expanded=False,
                ):
                    st.markdown(
                        """
**A — Not represented in PlantCyc**  
No conservative identity-equivalent PlantCyc frame was found. This means the
current knowledge base cannot assess biosynthetic support; it is **not evidence
against the chemical annotation**.

**B — PlantCyc compound without curated network context**  
The identity exists in PlantCyc, but its matched frame does not participate in a
curated reaction/pathway edge available to the Atlas.

**C — Curated biosynthetic context present, but absent from study context**  
The compound participates in the curated PlantCyc network, but no other detected
compound is reachable within the experimental module cutoff (three network steps).

**D — Potential identity-reconciliation gap**  
The raw PlantCyc network contains a connected identity and another detected
compound within the module cutoff, but the experimental module is still empty.
This is a software/integration review flag and should be inspected before a
biological interpretation is made.

The audit also reports the nearest other detected compound, curated-network
distance, and the shortest PlantCyc path whenever one is available.
                        """
                    )

                preferred_audit_cols = [
                    "audit_code",
                    "audit_outcome",
                    "name",
                    "plantcyc_identity_found",
                    "plantcyc_identity_method",
                    "plantcyc_frame_ids",
                    "curated_reaction_count",
                    "curated_pathway_count",
                    "nearest_detected_name",
                    "nearest_detected_network_distance",
                    "nearest_detected_path_names",
                    "identity_reconciliation_recorded",
                    "identity_reconciliation_methods",
                    "audit_interpretation",
                ]
                st.dataframe(
                    unsupported_coverage_audit[[
                        c for c in preferred_audit_cols
                        if c in unsupported_coverage_audit.columns
                    ]],
                    use_container_width=True,
                    hide_index=True,
                )
                passive_download_button(st, 
                    "Download unsupported coverage audit",
                    unsupported_coverage_audit.to_csv(index=False).encode("utf-8"),
                    "plant_atlas_unsupported_coverage_audit.csv",
                    "text/csv",
                    use_container_width=True,
                )

            # ==============================================================
            # Experimental Validation Audit
            # ==============================================================
            validation_keys = [
                "experimental_validation_audit", "experimental_validation_confusion",
                "experimental_validation_audit_summary", "experimental_validation_set_v2",
                "experimental_validation_set_v2_final_review",
                "experimental_validation_set_v2_final_summary",
                "experimental_direct_anchor_vs_current_state",
                "experimental_direct_anchor_vs_expected_v2",
            ]
            if all(k in st.session_state for k in validation_keys):
                validation_audit = st.session_state["experimental_validation_audit"]
                validation_confusion = st.session_state["experimental_validation_confusion"]
                validation_audit_summary = st.session_state["experimental_validation_audit_summary"]
                validation_v2 = st.session_state["experimental_validation_set_v2"]
                validation_v2_final_review = st.session_state["experimental_validation_set_v2_final_review"]
                validation_v2_final_summary = st.session_state["experimental_validation_set_v2_final_summary"]
                direct_state_matrix_export = st.session_state["experimental_direct_anchor_vs_current_state"]
                direct_expected_v2_matrix_export = st.session_state["experimental_direct_anchor_vs_expected_v2"]
            else:
                validation_audit, validation_confusion, validation_audit_summary, validation_v2 = (
                    experimental_validation_audit(plausibility_results)
                )
                validation_v2_final_review, validation_v2_final_summary = build_validation_set_v2_final_review(
                    validation_audit, validation_v2
                )
                if not validation_audit.empty:
                    direct_state_matrix_export = pd.crosstab(
                        validation_audit["direct_anchor_class"], validation_audit["calculated_state"], dropna=False
                    ).reset_index()
                    direct_expected_v2_matrix_export = pd.crosstab(
                        validation_audit["direct_anchor_class"], validation_audit["proposed_expected_state_v2"], dropna=False
                    ).reset_index()
                else:
                    direct_state_matrix_export = pd.DataFrame()
                    direct_expected_v2_matrix_export = pd.DataFrame()
                st.session_state["experimental_validation_audit"] = validation_audit
                st.session_state["experimental_validation_confusion"] = validation_confusion
                st.session_state["experimental_validation_audit_summary"] = validation_audit_summary
                st.session_state["experimental_validation_set_v2"] = validation_v2
                st.session_state["experimental_validation_set_v2_final_review"] = validation_v2_final_review
                st.session_state["experimental_validation_set_v2_final_summary"] = validation_v2_final_summary
                st.session_state["experimental_direct_anchor_vs_current_state"] = direct_state_matrix_export
                st.session_state["experimental_direct_anchor_vs_expected_v2"] = direct_expected_v2_matrix_export

            st.divider()
            st.markdown("##### Experimental Validation Audit — before threshold tuning")
            st.caption(
                "Audit the manually defined expected states before changing Engine v3.1. "
                "This layer does not modify scores, weights, thresholds, modules, or calculated states."
            )

            with st.expander(
                "Why audit expected labels before changing the Engine?",
                expanded=False,
            ):
                st.markdown(
                    """
The validation `expected_state` is treated here as a **human validation
hypothesis**, not as biological ground truth.

The audit separates disagreements into:

- **Agreement** — expected and calculated states already agree.
- **Likely interpretation/threshold issue** — strong curated evidence is present,
  but the provisional Supported/Plausible boundary appears to drive the disagreement.
- **Likely expected-state issue** — the manually assigned expectation appears too
  conservative given the recovered curated module.
- **Negative-control design issue** — a compound designated as a negative control
  has its own curated biosynthetic support in the multi-route metabolome. Such a
  compound is not a clean negative merely because it lies outside the original
  focal pathway.
- **Potential Engine failure** — a disagreement remains unexplained and should be
  reviewed individually before any threshold tuning.

**Validation set v2 is deliberately conservative.** Expected labels are changed
only for strong likely expected-state issues. Suspect negative controls are
excluded from the v2 draft rather than relabeled to make the Engine look better.
Threshold/interpretation cases and potential Engine failures remain in the set as
challenge cases.

No Engine parameter is optimized against this audit.
                    """
                )

            if validation_audit.empty:
                st.info(
                    "No compounds with a pre-defined expected validation state "
                    "are available for audit."
                )
            else:
                a1, a2, a3, a4, a5 = st.columns(5)
                a1.metric(
                    "Evaluated",
                    validation_audit_summary.get("evaluable_compounds", 0),
                )
                a2.metric(
                    "Agreement",
                    validation_audit_summary.get("agreement", 0),
                )
                a3.metric(
                    "Threshold / interpretation",
                    validation_audit_summary.get(
                        "likely_threshold_interpretation_issue", 0
                    ),
                )
                a4.metric(
                    "Expected-label issue",
                    validation_audit_summary.get(
                        "likely_expected_state_issue", 0
                    ),
                )
                a5.metric(
                    "Potential Engine failure",
                    validation_audit_summary.get(
                        "potential_engine_failure", 0
                    ),
                )

                b1, b2, b3, b4 = st.columns(4)
                b1.metric(
                    "Exact agreement",
                    f"{validation_audit_summary.get('exact_agreement_fraction', 0.0):.1%}",
                )
                b2.metric(
                    "Negative-control design",
                    validation_audit_summary.get(
                        "negative_control_design_issue", 0
                    ),
                )
                b3.metric(
                    "Included in v2 draft",
                    validation_audit_summary.get(
                        "validation_v2_included", 0
                    ),
                )
                b4.metric(
                    "Proposed label changes",
                    validation_audit_summary.get(
                        "proposed_expected_state_changes", 0
                    ),
                )

                st.markdown("###### Biosynthetic support topology")
                st.caption(
                    "This describes how support is organized in the curated network; "
                    "it does not change the calculated biosynthetic state."
                )
                t1, t2, t3, t4 = st.columns(4)
                t1.metric(
                    "Direct local support",
                    validation_audit_summary.get("direct_local_support", 0),
                )
                t2.metric(
                    "Pathway / module support",
                    validation_audit_summary.get("pathway_module_support", 0),
                )
                t3.metric(
                    "Distant network support",
                    validation_audit_summary.get("distant_network_support", 0),
                )
                t4.metric(
                    "No curated module support",
                    validation_audit_summary.get("no_curated_module_support", 0),
                )

                topology_view_cols = [
                    c for c in [
                        "name",
                        "expected_state_v1",
                        "calculated_state",
                        "support_topology",
                        "direct_detected_support_count",
                        "direct_detected_supporters",
                        "shared_pathway_support_count",
                        "shared_pathway_supporters",
                        "distance2_support_count",
                        "distance3_support_count",
                        "module_biosynthetic_plausibility",
                        "module_context_coherence",
                        "audit_diagnosis",
                    ]
                    if c in validation_audit.columns
                ]
                st.dataframe(
                    validation_audit[topology_view_cols],
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "module_biosynthetic_plausibility": st.column_config.ProgressColumn(
                            "Module score",
                            min_value=0.0,
                            max_value=1.0,
                            format="%.2f",
                        ),
                        "module_context_coherence": st.column_config.ProgressColumn(
                            "Module coherence",
                            min_value=0.0,
                            max_value=1.0,
                            format="%.2f",
                        ),
                    },
                )

                with st.expander(
                    "How to interpret support topology",
                    expanded=False,
                ):
                    st.markdown(
                        """
**Direct local support** — at least one other detected compound is connected by
a direct curated biosynthetic reaction. This is the strongest topological
support for the current experimental context.

**Pathway/module support** — no direct detected reaction partner is present, but
the candidate shares curated pathway or module context with other detected
compounds.

**Distant network support** — the annotation is supported mainly through curated
network paths, typically at distance 2-3, rather than by a direct reaction or
strong shared-pathway evidence.

This diagnostic should be interpreted together with the module score and
experimental state. It is intentionally **not** used as an additional score or
threshold during the validation phase.
                        """
                    )

                st.markdown("###### Direct-anchor evidence decomposition")
                st.caption(
                    "Direct evidence is now classified objectively as Multiple / Single / No "
                    "direct anchor. Pathway and module reinforcement remain separate descriptors."
                )

                d1, d2, d3 = st.columns(3)
                d1.metric(
                    "Multiple direct anchors",
                    validation_audit_summary.get("multiple_direct_anchors", 0),
                )
                d2.metric(
                    "Single direct anchor",
                    validation_audit_summary.get("single_direct_anchor", 0),
                )
                d3.metric(
                    "No direct anchor",
                    validation_audit_summary.get("no_direct_anchor", 0),
                )

                direct_cols = [
                    c for c in [
                        "name",
                        "expected_state_v1",
                        "calculated_state",
                        "direct_anchor_class",
                        "direct_partner_count",
                        "direct_partners",
                        "shared_pathway_partner_count",
                        "shared_pathway_partners",
                        "module_size",
                        "module_pathway_coverage",
                        "module_mean_network_coverage",
                        "module_context_coherence",
                        "module_biosynthetic_plausibility",
                        "ambiguity_flag",
                        "audit_diagnosis",
                        "direct_anchor_reason",
                    ]
                    if c in validation_audit.columns
                ]

                direct_view = validation_audit.copy()
                direct_view = direct_view.sort_values(
                    [
                        "direct_anchor_rank",
                        "direct_partner_count",
                        "shared_pathway_partner_count",
                        "name",
                    ],
                    ascending=[True, False, False, True],
                )

                st.dataframe(
                    direct_view[direct_cols],
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "module_biosynthetic_plausibility": st.column_config.ProgressColumn(
                            "Module score",
                            min_value=0.0,
                            max_value=1.0,
                            format="%.2f",
                        ),
                        "module_context_coherence": st.column_config.ProgressColumn(
                            "Module coherence",
                            min_value=0.0,
                            max_value=1.0,
                            format="%.2f",
                        ),
                        "module_pathway_coverage": st.column_config.ProgressColumn(
                            "Pathway coverage",
                            min_value=0.0,
                            max_value=1.0,
                            format="%.2f",
                        ),
                        "module_mean_network_coverage": st.column_config.ProgressColumn(
                            "Mean network coverage",
                            min_value=0.0,
                            max_value=1.0,
                            format="%.2f",
                        ),
                    },
                )

                with st.expander(
                    "Direct Evidence × Current State",
                    expanded=True,
                ):
                    direct_state_matrix = pd.crosstab(
                        validation_audit["direct_anchor_class"],
                        validation_audit["calculated_state"],
                        dropna=False,
                    ).reset_index()
                    st.dataframe(
                        direct_state_matrix,
                        use_container_width=True,
                        hide_index=True,
                    )

                with st.expander(
                    "Direct Evidence × Expected v2",
                    expanded=False,
                ):
                    expected_v2_matrix = pd.crosstab(
                        validation_audit["direct_anchor_class"],
                        validation_audit["proposed_expected_state_v2"],
                        dropna=False,
                    ).reset_index()
                    st.dataframe(
                        expected_v2_matrix,
                        use_container_width=True,
                        hide_index=True,
                    )

                with st.expander(
                    "How to interpret direct-anchor evidence",
                    expanded=False,
                ):
                    st.markdown(
                        """
**Multiple direct anchors** — two or more detected compounds are connected to
the candidate by direct curated biosynthetic reactions.

**Single direct anchor** — exactly one detected compound is connected by a direct
curated reaction.

**No direct anchor** — no detected compound is connected by a direct curated
reaction.

Pathway/module reinforcement is intentionally kept separate and should be read
from `shared_pathway_partner_count`, `module_size`, `module_pathway_coverage`,
`module_mean_network_coverage`, and `module_context_coherence`.

This avoids embedding a second hidden threshold inside the audit. The purpose is
to test whether **Multiple direct anchors + no ambiguity** naturally behaves as
strong evidence for **Biosynthetically supported** before changing the Engine.
                        """
                    )

                st.markdown("###### Audit of the matched validation compounds")
                st.dataframe(
                    validation_audit,
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "module_biosynthetic_plausibility": st.column_config.ProgressColumn(
                            "Module score",
                            min_value=0.0,
                            max_value=1.0,
                            format="%.2f",
                        ),
                        "module_context_coherence": st.column_config.ProgressColumn(
                            "Module coherence",
                            min_value=0.0,
                            max_value=1.0,
                            format="%.2f",
                        ),
                    },
                )

                with st.expander(
                    "Expected × calculated state matrix",
                    expanded=False,
                ):
                    st.dataframe(
                        validation_confusion,
                        use_container_width=True,
                        hide_index=True,
                    )

                with st.expander(
                    "Validation set v2 — audited draft",
                    expanded=True,
                ):
                    st.caption(
                        "This is a draft validation design, not a new Engine result. "
                        "Rows with include_in_validation_v2 = False should be replaced "
                        "or independently justified before the next validation round."
                    )
                    st.dataframe(
                        validation_v2,
                        use_container_width=True,
                        hide_index=True,
                    )

                va1, va2, va3 = st.columns(3)
                passive_download_button(va1, 
                    "Download validation audit",
                    validation_audit.to_csv(index=False).encode("utf-8"),
                    "plant_atlas_experimental_validation_audit.csv",
                    "text/csv",
                    use_container_width=True,
                    key="download_experimental_validation_audit",
                )
                passive_download_button(va2, 
                    "Download Expected × Calculated matrix",
                    validation_confusion.to_csv(index=False).encode("utf-8"),
                    "plant_atlas_experimental_validation_expected_vs_calculated.csv",
                    "text/csv",
                    use_container_width=True,
                    key="download_experimental_validation_confusion",
                )
                passive_download_button(va3, 
                    "Download validation set v2 draft",
                    validation_v2.to_csv(index=False).encode("utf-8"),
                    "plant_atlas_experimental_validation_set_v2_draft.csv",
                    "text/csv",
                    use_container_width=True,
                    key="download_experimental_validation_v2",
                )

            st.divider()
            st.markdown("##### Validation Set v2 — Final Review")
            st.caption(
                "Final expert review of the validation hypotheses before any "
                "Supported/Plausible rule is changed. Engine v3.1 remains frozen."
            )

            if validation_v2_final_review.empty:
                st.info("No validation cases are available for final review.")
            else:
                f1, f2, f3, f4 = st.columns(4)
                f1.metric(
                    "Reviewed compounds",
                    validation_v2_final_summary.get("reviewed_compounds", 0),
                )
                f2.metric(
                    "Included in v2",
                    validation_v2_final_summary.get("final_v2_included", 0),
                )
                f3.metric(
                    "v1 → v2 label changes",
                    validation_v2_final_summary.get("final_v2_label_changes", 0),
                )
                f4.metric(
                    "Challenge cases",
                    validation_v2_final_summary.get("challenge_cases", 0),
                )

                final_review_cols = [
                    c for c in [
                        "name",
                        "expected_state_v1",
                        "calculated_state",
                        "direct_anchor_class",
                        "direct_partner_count",
                        "audit_diagnosis",
                        "proposed_expected_state_v2_final",
                        "v2_review_status",
                        "v2_final_rationale",
                    ]
                    if c in validation_v2_final_review.columns
                ]
                st.dataframe(
                    validation_v2_final_review[final_review_cols],
                    use_container_width=True,
                    hide_index=True,
                )

                with st.expander(
                    "Expert-review decisions frozen in validation set v2",
                    expanded=True,
                ):
                    st.markdown(
                        """
**(-)-epicatechin → Plausible**

No direct detected biosynthetic anchor is present. The annotation is supported
through pathway/module context, so it should not be used to force the Engine to
produce `Biosynthetically supported`.

**a coumarin → Plausible**

The chemical identity is underspecified and no direct detected biosynthetic
anchor is present. Pathway/module support is compatible with `Plausible`, but
does not justify a strong Supported expectation.

**trans-resveratrol → challenge case**

The original `Biosynthetically supported` expectation is retained deliberately.
Its support is route/network-level rather than based on an immediate detected
reaction partner. This case will test the future Supported/Plausible semantics
rather than being relabeled to match the current Engine.
                        """
                    )

                passive_download_button(st, 
                    "Download validation set v2 final review",
                    validation_v2_final_review.to_csv(index=False).encode("utf-8"),
                    "plant_atlas_experimental_validation_set_v2_final_review.csv",
                    "text/csv",
                    use_container_width=True,
                    key="download_experimental_validation_v2_final_review",
                )

            st.markdown("##### Experimental plausibility diagnostics")

            with st.expander(
                "How to use the diagnostic tables",
                expanded=False,
            ):
                st.markdown(
                    """
The diagnostic layer does **not** alter the Engine result. It explains why a
compound received its current experimental status.

Use it to answer questions such as:

- **module_size = 0** — why was no biosynthetic module recovered?
- **small/local module** — is a Supported/Plausible call based on only one or two compounds?
- **module vs global context** — did Module Context rescue a compound that looked weak only because unrelated pathways were present in the sample?
- **expected-state disagreement** — which validation compounds behave differently from the manually defined expectation?
- **high structure / low biosynthesis** — is structural similarity carrying the interpretation without sufficient curated support?

`module_basis` lists why each observed compound entered the candidate-specific
module: direct reaction, shared pathway, or network distance.
                    """
                )

            d1, d2, d3 = st.columns(3)
            d1.metric(
                "Cases requiring review",
                len(experimental_review),
            )
            d2.metric(
                "No module recovered",
                int(
                    experimental_diagnostics.get(
                        "no_module_context",
                        pd.Series(dtype=bool),
                    ).sum()
                ),
            )
            d3.metric(
                "Expected-state disagreements",
                int(
                    experimental_diagnostics.get(
                        "expected_state_disagreement",
                        pd.Series(dtype=bool),
                    ).sum()
                ),
            )

            with st.expander(
                "Cases requiring review",
                expanded=True,
            ):
                if experimental_review.empty:
                    st.success(
                        "No experimental cases were automatically flagged for review."
                    )
                else:
                    st.dataframe(
                        experimental_review,
                        use_container_width=True,
                        hide_index=True,
                    )

            with st.expander(
                "Experimental identity reconciliation",
                expanded=False,
            ):
                identity_table = st.session_state.get(
                    "experimental_identity_reconciliation",
                    pd.DataFrame(),
                )
                if isinstance(identity_table, pd.DataFrame) and not identity_table.empty:
                    st.dataframe(
                        identity_table,
                        use_container_width=True,
                        hide_index=True,
                    )
                    passive_download_button(st, 
                        "Download identity reconciliation",
                        identity_table.to_csv(index=False).encode("utf-8"),
                        "plant_atlas_experimental_identity_reconciliation.csv",
                        "text/csv",
                        use_container_width=True,
                        key="download_experimental_identity_reconciliation",
                    )
                else:
                    st.info(
                        "No PlantCyc/Atlas frame reconciliation was required for this run."
                    )

            with st.expander(
                "Full experimental diagnostic table",
                expanded=False,
            ):
                st.dataframe(
                    experimental_diagnostics,
                    use_container_width=True,
                    hide_index=True,
                )

            with st.expander(
                "Module support evidence — compound → supporting compound",
                expanded=True,
            ):
                st.caption(
                    "Names, relation type, pathway/reaction evidence, and shortest curated path for each module member."
                )
                if experimental_module_evidence.empty:
                    st.info("No module-support relations were recovered for this run.")
                else:
                    st.dataframe(
                        experimental_module_evidence,
                        use_container_width=True,
                        hide_index=True,
                    )

            st.dataframe(
                plausibility_results,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "module_biosynthetic_plausibility": st.column_config.ProgressColumn(
                        "Biosynthetic plausibility",
                        min_value=0.0,
                        max_value=1.0,
                        format="%.2f",
                    )
                },
            )

            passive_download_button(st, 
                "Download biosynthetic plausibility CSV",
                plausibility_results.to_csv(index=False).encode("utf-8"),
                "plant_atlas_experimental_v31_biosynthetic_assessment.csv",
                "text/csv",
                use_container_width=False,
            )

            dl1, dl2, dl3 = st.columns(3)
            passive_download_button(dl1, 
                "Download diagnostics",
                experimental_diagnostics.to_csv(index=False).encode("utf-8"),
                "plant_atlas_experimental_plausibility_diagnostics.csv",
                "text/csv",
                use_container_width=True,
                key="download_experimental_diagnostics",
            )
            passive_download_button(dl2, 
                "Download cases requiring review",
                experimental_review.to_csv(index=False).encode("utf-8"),
                "plant_atlas_experimental_cases_requiring_review.csv",
                "text/csv",
                use_container_width=True,
                key="download_experimental_review",
            )
            passive_download_button(dl3, 
                "Download module support evidence",
                experimental_module_evidence.to_csv(index=False).encode("utf-8"),
                "plant_atlas_experimental_module_support_evidence.csv",
                "text/csv",
                use_container_width=True,
                key="download_experimental_module_evidence",
            )

            with st.expander("How to use this table experimentally", expanded=False):
                st.markdown(
                    """
Use the biosynthetic status as an **orthogonal annotation-confidence layer**.

- **Biosynthetically supported** — biosynthesis strengthens confidence in the proposed annotation.
- **Plausible** — no major biosynthetic concern, but support is incomplete.
- **Ambiguous** — biosynthetic context cannot resolve the annotation confidently; prioritize independent evidence.
- **Biosynthetically unsupported / suspicious** — review the annotation carefully, especially when MS/MS or identification confidence is also weak.

For ambiguous or suspicious annotations, inspect `strongest_evidence`,
`limiting_biosynthetic_evidence`, the individual v3.1 components, direct reactions,
shared pathways, and context coverage before drawing a conclusion.

The Atlas should never overwrite experimental identification evidence. Its purpose
is to add a biologically informed confidence layer.
                    """
                )

    with tabs[6]:
        st.markdown("#### Prospective Holdout Evaluation")
        st.caption(
            "Benchmark-only post-hoc validation. The holdout file is compared against the "
            "candidate universe and ranking only after the Atlas has already been built. "
            "It never enters candidate generation, scoring, or ranking."
        )
        with st.expander("How to use this benchmark", expanded=False):
            st.markdown(
                """
1. Build the Atlas using **only the visible/input compounds**.
2. Confirm that Candidate Prioritization has been generated.
3. Upload the previously frozen holdout reference here.
4. Click **Evaluate prospective holdout**.

The evaluator first checks for **holdout leakage** against the Atlas nodes actually
marked as `detected`. Exact InChIKey, LOTUS ID, and canonical SMILES are used first;
name-only leakage is considered only when the holdout lacks molecular identifiers.
If a hidden compound is already detected, the evaluation is blocked.

Reported metrics include candidate-generation recall, Recall@5/@10/@20/@50/
@100/@200, MRR, recovered ranks, candidate origin, and tier-specific performance
when a `holdout_tier` column is available.

This section is a **validation instrument only**. It is not part of the normal
experimental workflow because in a real prospective study the identities of
unobserved metabolites are, by definition, unknown.

For Recall@K and MRR, holdouts that were **not generated as candidates remain failures in the denominator**. This separates candidate-generation coverage from ranking performance. A frozen holdout set should not be repeatedly used to tune portal depth, similarity thresholds, or ranking weights; such tuning would turn a prospective evaluation into sensitivity analysis.
                """
            )

        # Use a versioned widget key so an old/wrong upload cannot survive
        # across app replacements or Streamlit reruns under the same session.
        holdout_widget_key = "prospective_holdout_upload_v3"

        reset_col, info_col = st.columns([1.2, 2.8])
        with reset_col:
            if st.button(
                "Clear holdout selection",
                key="clear_prospective_holdout_upload_v3",
                use_container_width=True,
            ):
                st.session_state.pop(holdout_widget_key, None)
                for _key in [
                    "prospective_holdout_results",
                    "prospective_holdout_summary",
                    "prospective_holdout_tier_summary",
                    "prospective_holdout_settings",
                ]:
                    st.session_state.pop(_key, None)
                st.rerun()
        with info_col:
            if uploaded_annotations is not None:
                st.caption(f"Current Study annotations file: {uploaded_annotations.name}")

        holdout_upload = st.file_uploader(
            "Frozen holdout reference",
            type=["csv", "tsv", "txt", "xlsx", "xls"],
            key=holdout_widget_key,
            help="Use a holdout table that was defined before this Atlas run. InChIKey is preferred.",
        )

        holdout_frame_preview = pd.DataFrame()
        if holdout_upload is not None:
            try:
                holdout_frame_preview = read_table(
                    holdout_upload.getvalue(), holdout_upload.name
                )
                st.caption(
                    f"Selected holdout file: {holdout_upload.name} "
                    f"({len(holdout_frame_preview):,} rows)"
                )
                prepared_preview = _prepare_holdout_reference(holdout_frame_preview)
                tier_counts = (
                    prepared_preview["holdout_tier"].value_counts().to_dict()
                    if "holdout_tier" in prepared_preview.columns
                    else {}
                )
                tier_counts = {str(k): int(v) for k, v in tier_counts.items() if str(k).strip()}
                if tier_counts:
                    st.caption(
                        "Frozen tier labels detected: "
                        + ", ".join(f"{tier} = {count}" for tier, count in tier_counts.items())
                    )
                else:
                    st.caption(
                        "No frozen holdout tier labels detected. Overall recovery metrics will still be valid, "
                        "but H1/H2/H3 summaries require a populated holdout_tier column."
                    )

                # Strong preflight warning before the evaluator is called.
                if uploaded_annotations is not None and (
                    holdout_upload.name == uploaded_annotations.name
                    or holdout_upload.getvalue() == uploaded_annotations.getvalue()
                ):
                    st.error(
                        "The selected holdout is the same file as Study annotations. "
                        "Choose the independent frozen holdout file before evaluating."
                    )
            except Exception as preview_exc:
                st.warning(f"Could not preview the holdout file: {preview_exc}")

        same_as_study = bool(
            holdout_upload is not None
            and uploaded_annotations is not None
            and (
                holdout_upload.name == uploaded_annotations.name
                or holdout_upload.getvalue() == uploaded_annotations.getvalue()
            )
        )

        phe1, phe2 = st.columns([1.2, 2.8])
        with phe1:
            evaluate_holdout_clicked = st.button(
                "Evaluate prospective holdout",
                use_container_width=True,
                key="run_prospective_holdout_evaluation",
                disabled=holdout_upload is None or candidate_prioritization.empty or same_as_study,
            )
        with phe2:
            if candidate_prioritization.empty:
                st.info("Build the Atlas first so a frozen candidate ranking is available.")
            else:
                st.caption(
                    f"Current frozen ranking: {len(candidate_prioritization):,} candidates. "
                    "Uploading a holdout does not rebuild it."
                )

        current_phe_signature = None
        if holdout_upload is not None and not candidate_prioritization.empty:
            current_phe_signature = _stable_run_signature(
                holdout_upload.getvalue(), holdout_upload.name, candidate_prioritization
            )
        if (
            evaluate_holdout_clicked
            and current_phe_signature
            and st.session_state.get("prospective_holdout_run_signature") == current_phe_signature
            and "prospective_holdout_results" in st.session_state
        ):
            st.info("This prospective holdout has already been evaluated against the current frozen ranking. Reusing the stored result.")
            evaluate_holdout_clicked = False

        if evaluate_holdout_clicked and holdout_upload is not None:
            try:
                holdout_frame = holdout_frame_preview.copy() if not holdout_frame_preview.empty else read_table(holdout_upload.getvalue(), holdout_upload.name)
                phe_results, phe_summary, phe_tiers, phe_settings = prospective_holdout_evaluation(
                    holdout_reference=holdout_frame,
                    candidate_prioritization=candidate_prioritization,
                    nodes=nodes,
                    matched_study=matched,
                )
                st.session_state["prospective_holdout_results"] = phe_results
                st.session_state["prospective_holdout_summary"] = phe_summary
                st.session_state["prospective_holdout_tier_summary"] = phe_tiers
                st.session_state["prospective_holdout_settings"] = phe_settings
                st.session_state["prospective_holdout_run_signature"] = current_phe_signature
                # New benchmark outputs invalidate only export snapshots, not analyses.
                st.session_state.pop("_benchmark_zip_snapshot_signature", None)
                st.session_state.pop("_complete_zip_snapshot_signature", None)
                st.success("Prospective holdout evaluation completed without leakage.")
            except Exception as exc:
                st.error("Prospective holdout evaluation could not be completed.")
                st.exception(exc)

        phe_results = st.session_state.get("prospective_holdout_results", pd.DataFrame())
        phe_summary = st.session_state.get("prospective_holdout_summary", pd.DataFrame())
        phe_tiers = st.session_state.get("prospective_holdout_tier_summary", pd.DataFrame())
        if isinstance(phe_summary, pd.DataFrame) and not phe_summary.empty:
            sm = phe_summary.iloc[0]
            m1, m2, m3, m4 = st.columns(4)
            m1.metric(
                "Generation recall",
                f"{int(sm.get('n_generated', 0))}/{int(sm.get('n_holdouts', 0))} "
                f"({100*float(sm.get('candidate_generation_recall', 0)):.1f}%)",
            )
            m2.metric("Recall@20", f"{100*float(sm.get('recall_at_20', 0)):.1f}%")
            m3.metric("Recall@50", f"{100*float(sm.get('recall_at_50', 0)):.1f}%")
            m4.metric("MRR", f"{float(sm.get('mrr_all_holdouts', 0)):.4f}")

            r1, r2, r3, r4 = st.columns(4)
            r1.metric("Recall@5", f"{100*float(sm.get('recall_at_5', 0)):.1f}%")
            r2.metric("Recall@10", f"{100*float(sm.get('recall_at_10', 0)):.1f}%")
            r3.metric("Recall@100", f"{100*float(sm.get('recall_at_100', 0)):.1f}%")
            median_rank = sm.get("median_rank_recovered", np.nan)
            r4.metric("Median recovered rank", "—" if pd.isna(median_rank) else f"{float(median_rank):.1f}")

            st.markdown("##### Holdout recovery and rank")
            show_cols = [
                c for c in [
                    "holdout_name", "holdout_tier", "generated_as_candidate",
                    "candidate_origin", "candidate_priority_rank",
                    "candidate_priority_score", "priority_direct_detected_anchor_count",
                    "priority_shortest_curated_distance", "priority_structural_score",
                    "holdout_match_method",
                ] if c in phe_results.columns
            ]
            st.dataframe(phe_results[show_cols], use_container_width=True, hide_index=True)

            if isinstance(phe_tiers, pd.DataFrame) and not phe_tiers.empty:
                st.markdown("##### Performance by frozen holdout tier")
                st.dataframe(phe_tiers, use_container_width=True, hide_index=True)
            elif "holdout_tier" in phe_results.columns:
                st.info(
                    "Tier-specific metrics are unavailable because the frozen holdout file has no populated holdout_tier values. "
                    "Add the pre-defined H1/H2/H3 tier labels to the holdout reference; tiers are never inferred from ranking results."
                )

            d1, d2, d3 = st.columns(3)
            passive_download_button(d1, 
                "Download holdout results",
                phe_results.to_csv(index=False).encode("utf-8"),
                "plant_atlas_prospective_holdout_results.csv",
                "text/csv",
                use_container_width=True,
                key="download_prospective_holdout_results",
            )
            passive_download_button(d2, 
                "Download holdout summary",
                phe_summary.to_csv(index=False).encode("utf-8"),
                "plant_atlas_prospective_holdout_summary.csv",
                "text/csv",
                use_container_width=True,
                key="download_prospective_holdout_summary",
            )
            passive_download_button(d3, 
                "Download tier summary",
                phe_tiers.to_csv(index=False).encode("utf-8") if not phe_tiers.empty else b"",
                "plant_atlas_prospective_holdout_tier_summary.csv",
                "text/csv",
                use_container_width=True,
                disabled=phe_tiers.empty,
                key="download_prospective_holdout_tiers",
            )

        st.divider()
        st.markdown("#### Legacy Engine Benchmark (v1–v2d)")

        with st.expander("How the legacy benchmark works", expanded=False):
            st.markdown(
                """
This mode performs **pathway-aware masked-metabolite recovery** without changing the Atlas network.

> **Important conceptual note:** `class`, `superclass`, and `TYPES` are retained in
> historical v2 benchmarks because they were part of those development experiments.
> The current **Engine v3 study-plausibility model does not use class identity as a
> biosynthetic constraint**. A precursor and product can legitimately occupy different
> chemical classes.

For each benchmark trial:

1. one real **PlantCyc pathway** is selected as the gold-standard context;
2. one metabolite from that pathway is temporarily hidden;
3. only the remaining metabolites from that **same pathway** are treated as visible biosynthetic context;
4. every compound in the loaded database is ranked by its best Morgan/Tanimoto similarity to those visible pathway compounds;
5. the benchmark records where the hidden true metabolite appears in that ranking.

When **All curated pathways** is selected, the app samples independent trials
across eligible PlantCyc pathways. It no longer merges all PlantCyc pathways
into one giant context.

This directly tests the **current structural-neighborhood layer** of the Biosynthetic Engine.

**Key metrics**

- **Recall@5 / @10 / @20** — fraction of hidden true metabolites recovered within the top 5, 10, or 20 candidates.
- **MRR (Mean Reciprocal Rank)** — rewards correct metabolites that appear near the top of the ranking.
- **Median rank** — typical ranking position of the hidden true metabolite.
- **Rank percentile** — normalized ranking performance across databases of different sizes.

The Benchmark now runs two engines on the **same masked trials**:

- **Engine v1** — structural similarity only (the frozen baseline).
- **Engine v2a** — structural similarity + class/superclass context + generic mass-transformation compatibility.
- **Engine v2b** — structural similarity + reaction-aware mass-pattern evidence.
- **Engine v2c** — fixes direct `TYPES → class → superclass` propagation and makes reaction support multiplicatively chemically conditioned.
- **Engine v2d** — distinguishes **compatible / partial / unknown / incompatible** evidence and adaptively renormalizes weights when evidence is missing.

For v2b, v2c, and v2d, the exact curated edges touching the masked metabolite are removed before scoring.

For v2d:

`Sreaction = SΔm × Sdirection × Schemical transition × Sreaction context`

but `Schemical transition` has explicit states. **Unknown is not zero** and, when evidence is unavailable, its weight is reduced rather than interpreted as evidence against the candidate. Explicit chemical incompatibility remains strongly penalized.
                """
            )

        if curated_edges.empty:
            st.info(
                "No PlantCyc curated edges are available for benchmarking."
            )
        else:
            try:
                benchmark_annotations = load_annotations_from_bytes(
                    uploaded_annotations.getvalue(),
                    uploaded_annotations.name,
                )
                benchmark_curated_edges = curated_edges.copy()

                with st.spinner("Reusing cached chemical search space…"):
                    benchmark_chemistry, benchmark_fingerprints = prepare_chemistry(
                        compounds.to_json(orient="split"),
                        radius,
                        n_bits,
                    )

                benchmark_resolved = resolve_curated_edges_for_benchmark(
                    benchmark_curated_edges,
                    benchmark_chemistry,
                )

                if benchmark_resolved.empty:
                    st.warning(
                        "None of the curated reaction endpoints could be resolved "
                        "to valid structures in the loaded compound database."
                    )
                else:
                    pathway_values = (
                        benchmark_resolved["pathway"]
                        .fillna("")
                        .astype(str)
                        .str.strip()
                    )
                    named_pathways = sorted(
                        value for value in pathway_values.unique() if value
                    )
                    pathway_options = ["All curated pathways"] + named_pathways

                    b1, b2, b3 = st.columns([1.5, 1, 1])
                    with b1:
                        benchmark_pathway = st.selectbox(
                            "Gold-standard pathway",
                            pathway_options,
                            index=0,
                            key="benchmark_pathway",
                        )
                    with b2:
                        benchmark_trials = st.number_input(
                            "Maximum masked trials",
                            min_value=3,
                            max_value=200,
                            value=20,
                            step=1,
                            key="benchmark_trials",
                        )
                    with b3:
                        benchmark_seed = st.number_input(
                            "Random seed",
                            min_value=0,
                            max_value=1_000_000,
                            value=42,
                            step=1,
                            key="benchmark_seed",
                        )

                    eligible_trials = build_benchmark_trials(
                        benchmark_resolved,
                        benchmark_chemistry,
                        benchmark_pathway,
                        plantcyc_reference=plantcyc_compounds,
                    )
                    eligible_pathways = len(
                        {trial["true_pathway"] for trial in eligible_trials}
                    )
                    eligible_hidden = len(
                        {trial["hidden_id"] for trial in eligible_trials}
                    )

                    info1, info2, info3, info4 = st.columns(4)
                    info1.metric(
                        "Resolved curated reactions",
                        f"{len(benchmark_resolved):,}",
                    )
                    info2.metric(
                        "Eligible PlantCyc pathways",
                        f"{eligible_pathways:,}",
                    )
                    info3.metric(
                        "Unique benchmark compounds",
                        f"{eligible_hidden:,}",
                    )
                    info4.metric(
                        "Candidate database",
                        f"{len(benchmark_chemistry):,}",
                    )

                    run_benchmark = st.button(
                        "Run masked-metabolite benchmark",
                        type="primary",
                        key="run_benchmark",
                    )

                    current_benchmark_run_signature = _stable_run_signature(
                        benchmark_pathway, int(benchmark_trials), int(benchmark_seed),
                        radius, n_bits, benchmark_resolved, benchmark_chemistry[["record_id"]]
                    )
                    if (
                        run_benchmark
                        and st.session_state.get("benchmark_run_signature") == current_benchmark_run_signature
                        and "benchmark_results" in st.session_state
                    ):
                        st.info("This masked-metabolite benchmark has already been run with the current settings. Reusing stored results.")
                        run_benchmark = False

                    if run_benchmark:
                        with st.spinner(
                            "Masking known pathway metabolites and ranking recovery candidates…"
                        ):
                            benchmark_results, benchmark_summary = (
                                pathway_leave_one_out_benchmark(
                                    chemistry=benchmark_chemistry,
                                    fingerprints=benchmark_fingerprints,
                                    resolved_edges=benchmark_resolved,
                                    pathway_name=benchmark_pathway,
                                    max_trials=int(benchmark_trials),
                                    random_seed=int(benchmark_seed),
                                    plantcyc_reference=plantcyc_compounds,
                                )
                            )
                            benchmark_v2a_results, benchmark_v2a_summary = (
                                pathway_leave_one_out_benchmark_v2a(
                                    chemistry=benchmark_chemistry,
                                    fingerprints=benchmark_fingerprints,
                                    resolved_edges=benchmark_resolved,
                                    pathway_name=benchmark_pathway,
                                    max_trials=int(benchmark_trials),
                                    random_seed=int(benchmark_seed),
                                    plantcyc_reference=plantcyc_compounds,
                                )
                            )
                            benchmark_v2b_results, benchmark_v2b_summary = (
                                pathway_leave_one_out_benchmark_v2b(
                                    chemistry=benchmark_chemistry,
                                    fingerprints=benchmark_fingerprints,
                                    resolved_edges=benchmark_resolved,
                                    pathway_name=benchmark_pathway,
                                    max_trials=int(benchmark_trials),
                                    random_seed=int(benchmark_seed),
                                    plantcyc_reference=plantcyc_compounds,
                                )
                            )
                            benchmark_v2c_results, benchmark_v2c_summary = (
                                pathway_leave_one_out_benchmark_v2c(
                                    chemistry=benchmark_chemistry,
                                    fingerprints=benchmark_fingerprints,
                                    resolved_edges=benchmark_resolved,
                                    pathway_name=benchmark_pathway,
                                    max_trials=int(benchmark_trials),
                                    random_seed=int(benchmark_seed),
                                    plantcyc_reference=plantcyc_compounds,
                                )
                            )
                            benchmark_v2d_results, benchmark_v2d_summary = (
                                pathway_leave_one_out_benchmark_v2d(
                                    chemistry=benchmark_chemistry,
                                    fingerprints=benchmark_fingerprints,
                                    resolved_edges=benchmark_resolved,
                                    pathway_name=benchmark_pathway,
                                    max_trials=int(benchmark_trials),
                                    random_seed=int(benchmark_seed),
                                    plantcyc_reference=plantcyc_compounds,
                                )
                            )

                        st.session_state["benchmark_results"] = benchmark_results
                        st.session_state["benchmark_summary"] = benchmark_summary
                        st.session_state["benchmark_v2a_results"] = benchmark_v2a_results
                        st.session_state["benchmark_v2a_summary"] = benchmark_v2a_summary
                        st.session_state["benchmark_v2b_results"] = benchmark_v2b_results
                        st.session_state["benchmark_v2b_summary"] = benchmark_v2b_summary
                        st.session_state["benchmark_v2c_results"] = benchmark_v2c_results
                        st.session_state["benchmark_v2c_summary"] = benchmark_v2c_summary
                        st.session_state["benchmark_v2d_results"] = benchmark_v2d_results
                        st.session_state["benchmark_v2d_summary"] = benchmark_v2d_summary
                        st.session_state["benchmark_settings"] = {
                            "pathway": benchmark_pathway,
                            "max_trials": int(benchmark_trials),
                            "random_seed": int(benchmark_seed),
                            "radius": radius,
                            "n_bits": n_bits,
                            "database_records": len(benchmark_chemistry),
                            "v2a_structure_weight": ENGINE_V2A_WEIGHTS["structure"],
                            "v2a_class_weight": ENGINE_V2A_WEIGHTS["class_context"],
                            "v2a_transformation_weight": ENGINE_V2A_WEIGHTS["transformation"],
                            "v2b_structure_weight": ENGINE_V2B_WEIGHTS["structure"],
                            "v2b_class_weight": ENGINE_V2B_WEIGHTS["class_context"],
                            "v2b_reaction_weight": ENGINE_V2B_WEIGHTS["reaction_context"],
                            "v2b_reaction_mass_tolerance": REACTION_AWARE_MASS_TOLERANCE,
                            "v2c_structure_weight": ENGINE_V2C_WEIGHTS["structure"],
                            "v2c_class_weight": ENGINE_V2C_WEIGHTS["class_context"],
                            "v2c_reaction_weight": ENGINE_V2C_WEIGHTS["reaction_context"],
                            "v2c_reaction_mass_tolerance": REACTION_AWARE_MASS_TOLERANCE,
                            "v2d_structure_weight": ENGINE_V2D_WEIGHTS["structure"],
                            "v2d_class_weight": ENGINE_V2D_WEIGHTS["class_context"],
                            "v2d_reaction_weight": ENGINE_V2D_WEIGHTS["reaction_context"],
                            "v2d_unknown_chemical_factor": CHEMICAL_UNKNOWN,
                            "v2d_incompatible_chemical_factor": CHEMICAL_INCOMPATIBLE,
                        }
                        st.session_state["benchmark_run_signature"] = current_benchmark_run_signature
                        st.session_state.pop("_benchmark_zip_snapshot_signature", None)
                        st.session_state.pop("_complete_zip_snapshot_signature", None)

                    if (
                        "benchmark_results" in st.session_state
                        and "benchmark_summary" in st.session_state
                        and "benchmark_v2a_results" in st.session_state
                        and "benchmark_v2a_summary" in st.session_state
                        and "benchmark_v2b_results" in st.session_state
                        and "benchmark_v2b_summary" in st.session_state
                        and "benchmark_v2c_results" in st.session_state
                        and "benchmark_v2c_summary" in st.session_state
                        and "benchmark_v2d_results" in st.session_state
                        and "benchmark_v2d_summary" in st.session_state
                    ):
                        benchmark_results = st.session_state["benchmark_results"]
                        benchmark_summary = st.session_state["benchmark_summary"]
                        benchmark_v2a_results = st.session_state["benchmark_v2a_results"]
                        benchmark_v2a_summary = st.session_state["benchmark_v2a_summary"]
                        benchmark_v2b_results = st.session_state["benchmark_v2b_results"]
                        benchmark_v2b_summary = st.session_state["benchmark_v2b_summary"]
                        benchmark_v2c_results = st.session_state["benchmark_v2c_results"]
                        benchmark_v2c_summary = st.session_state["benchmark_v2c_summary"]
                        benchmark_v2d_results = st.session_state["benchmark_v2d_results"]
                        benchmark_v2d_summary = st.session_state["benchmark_v2d_summary"]

                        with st.expander(
                            "Frozen Engine v1 baseline",
                            expanded=False,
                        ):
                            st.markdown(
                                f"""
**{BASELINE_V1['label']}**

These values are kept as the fixed reference for future Engine v2 comparisons.

| Metric | Frozen v1 |
|---|---:|
| Recall@5 | {BASELINE_V1['recall_at_5']:.1%} |
| Recall@10 | {BASELINE_V1['recall_at_10']:.1%} |
| Recall@20 | {BASELINE_V1['recall_at_20']:.1%} |
| MRR | {BASELINE_V1['mrr']:.3f} |
| Median rank | {BASELINE_V1['median_rank']:.1f} |
| Mean rank | {BASELINE_V1['mean_rank']:.1f} |
| Median similarity | {BASELINE_V1['median_similarity']:.3f} |
| Pathways tested | {BASELINE_V1['pathways_tested']} |

**{BASELINE_V2A['label']}**

| Metric | Frozen v2a |
|---|---:|
| Recall@5 | {BASELINE_V2A['recall_at_5']:.1%} |
| Recall@10 | {BASELINE_V2A['recall_at_10']:.1%} |
| Recall@20 | {BASELINE_V2A['recall_at_20']:.1%} |
| MRR | {BASELINE_V2A['mrr']:.3f} |
| Median rank | {BASELINE_V2A['median_rank']:.1f} |
| Mean rank | {BASELINE_V2A['mean_rank']:.1f} |
| Pathways tested | {BASELINE_V2A['pathways_tested']} |

**{BASELINE_V2B['label']}**

| Metric | Frozen v2b |
|---|---:|
| Recall@5 | {BASELINE_V2B['recall_at_5']:.1%} |
| Recall@10 | {BASELINE_V2B['recall_at_10']:.1%} |
| Recall@20 | {BASELINE_V2B['recall_at_20']:.1%} |
| MRR | {BASELINE_V2B['mrr']:.3f} |
| Median rank | {BASELINE_V2B['median_rank']:.1f} |
| Mean rank | {BASELINE_V2B['mean_rank']:.1f} |
| Pathways tested | {BASELINE_V2B['pathways_tested']} |

**{BASELINE_V2C['label']}**

| Metric | Frozen v2c |
|---|---:|
| Recall@5 | {BASELINE_V2C['recall_at_5']:.1%} |
| Recall@10 | {BASELINE_V2C['recall_at_10']:.1%} |
| Recall@20 | {BASELINE_V2C['recall_at_20']:.1%} |
| MRR | {BASELINE_V2C['mrr']:.3f} |
| Median rank | {BASELINE_V2C['median_rank']:.1f} |
| Mean rank | {BASELINE_V2C['mean_rank']:.1f} |
| Pathways tested | {BASELINE_V2C['pathways_tested']} |
                                """
                            )
                            st.caption(
                                "These are historical baseline values and are not "
                                "recalculated when metadata enrichment changes."
                            )

                        st.markdown("##### Engine v1 vs Engine v2a vs Engine v2b vs Engine v2c vs Engine v2d")
                        comparison = pd.DataFrame(
                            {
                                "Metric": [
                                    "Recall@5", "Recall@10", "Recall@20", "MRR",
                                    "Median rank", "Mean rank"
                                ],
                                "Engine v1": [
                                    benchmark_summary["recall_at_5"],
                                    benchmark_summary["recall_at_10"],
                                    benchmark_summary["recall_at_20"],
                                    benchmark_summary["mrr"],
                                    benchmark_summary["median_rank"],
                                    benchmark_summary["mean_rank"],
                                ],
                                "Engine v2a": [
                                    benchmark_v2a_summary["recall_at_5"],
                                    benchmark_v2a_summary["recall_at_10"],
                                    benchmark_v2a_summary["recall_at_20"],
                                    benchmark_v2a_summary["mrr"],
                                    benchmark_v2a_summary["median_rank"],
                                    benchmark_v2a_summary["mean_rank"],
                                ],
                                "Engine v2b": [
                                    benchmark_v2b_summary["recall_at_5"],
                                    benchmark_v2b_summary["recall_at_10"],
                                    benchmark_v2b_summary["recall_at_20"],
                                    benchmark_v2b_summary["mrr"],
                                    benchmark_v2b_summary["median_rank"],
                                    benchmark_v2b_summary["mean_rank"],
                                ],
                                "Engine v2c": [
                                    benchmark_v2c_summary["recall_at_5"],
                                    benchmark_v2c_summary["recall_at_10"],
                                    benchmark_v2c_summary["recall_at_20"],
                                    benchmark_v2c_summary["mrr"],
                                    benchmark_v2c_summary["median_rank"],
                                    benchmark_v2c_summary["mean_rank"],
                                ],
                                "Engine v2d": [
                                    benchmark_v2d_summary["recall_at_5"],
                                    benchmark_v2d_summary["recall_at_10"],
                                    benchmark_v2d_summary["recall_at_20"],
                                    benchmark_v2d_summary["mrr"],
                                    benchmark_v2d_summary["median_rank"],
                                    benchmark_v2d_summary["mean_rank"],
                                ],
                            }
                        )
                        for version in ["v2a", "v2b", "v2c", "v2d"]:
                            comparison[f"Δ {version}-v1"] = (
                                comparison[f"Engine {version}"]
                                - comparison["Engine v1"]
                            )
                        st.dataframe(comparison, use_container_width=True, hide_index=True)
                        st.caption(
                            "v2d distinguishes compatible / partial / unknown / incompatible "
                            "chemical evidence and adaptively renormalizes weights when "
                            "class or reaction evidence is unavailable. Missing evidence "
                            "therefore no longer behaves like evidence against an annotation."
                        )

                        st.markdown("##### Engine v1 performance")
                        bm1, bm2, bm3, bm4 = st.columns(4)
                        bm1.metric(
                            "Recall@5",
                            f"{benchmark_summary['recall_at_5']:.1%}",
                        )
                        bm2.metric(
                            "Recall@10",
                            f"{benchmark_summary['recall_at_10']:.1%}",
                        )
                        bm3.metric(
                            "Recall@20",
                            f"{benchmark_summary['recall_at_20']:.1%}",
                        )
                        bm4.metric(
                            "MRR",
                            f"{benchmark_summary['mrr']:.3f}",
                        )

                        bm5, bm6, bm7, bm8, bm9 = st.columns(5)
                        bm5.metric(
                            "Median rank",
                            f"{benchmark_summary['median_rank']:.1f}",
                        )
                        bm6.metric(
                            "Mean rank",
                            f"{benchmark_summary['mean_rank']:.1f}",
                        )
                        bm7.metric(
                            "Median similarity",
                            f"{benchmark_summary['median_similarity']:.3f}",
                        )
                        bm8.metric(
                            "Median rank percentile",
                            f"{benchmark_summary['median_rank_percentile']:.1%}",
                        )
                        bm9.metric(
                            "Pathways tested",
                            f"{int(benchmark_summary.get('pathways_tested', 0)):,}",
                        )

                        st.markdown("##### Engine v2a performance")
                        v21, v22, v23, v24 = st.columns(4)
                        v21.metric("Recall@5", f"{benchmark_v2a_summary['recall_at_5']:.1%}")
                        v22.metric("Recall@10", f"{benchmark_v2a_summary['recall_at_10']:.1%}")
                        v23.metric("Recall@20", f"{benchmark_v2a_summary['recall_at_20']:.1%}")
                        v24.metric("MRR", f"{benchmark_v2a_summary['mrr']:.3f}")
                        v25, v26, v27, v28 = st.columns(4)
                        v25.metric("Median rank", f"{benchmark_v2a_summary['median_rank']:.1f}")
                        v26.metric("Mean rank", f"{benchmark_v2a_summary['mean_rank']:.1f}")
                        v27.metric("Median class support", f"{benchmark_v2a_summary['median_class']:.2f}")
                        v28.metric("Median transformation support", f"{benchmark_v2a_summary['median_transformation']:.2f}")

                        st.markdown("##### Engine v2b performance")
                        b21, b22, b23, b24 = st.columns(4)
                        b21.metric("Recall@5", f"{benchmark_v2b_summary['recall_at_5']:.1%}")
                        b22.metric("Recall@10", f"{benchmark_v2b_summary['recall_at_10']:.1%}")
                        b23.metric("Recall@20", f"{benchmark_v2b_summary['recall_at_20']:.1%}")
                        b24.metric("MRR", f"{benchmark_v2b_summary['mrr']:.3f}")
                        b25, b26, b27, b28 = st.columns(4)
                        b25.metric("Median rank", f"{benchmark_v2b_summary['median_rank']:.1f}")
                        b26.metric("Mean rank", f"{benchmark_v2b_summary['mean_rank']:.1f}")
                        b27.metric("Median class support", f"{benchmark_v2b_summary['median_class']:.2f}")
                        b28.metric("Median reaction support", f"{benchmark_v2b_summary['median_reaction']:.2f}")

                        c21, c22, c23 = st.columns(3)
                        c21.metric(
                            "Hidden compounds with class",
                            f"{benchmark_v2b_summary['classified_hidden_fraction']:.1%}",
                        )
                        c22.metric(
                            "Hidden compounds with superclass",
                            f"{benchmark_v2b_summary['superclass_hidden_fraction']:.1%}",
                        )
                        c23.metric(
                            "Median class-transition support",
                            f"{benchmark_v2b_summary['median_class_transition']:.2f}",
                        )

                        st.markdown("##### Engine v2c performance")
                        d21, d22, d23, d24 = st.columns(4)
                        d21.metric("Recall@5", f"{benchmark_v2c_summary['recall_at_5']:.1%}")
                        d22.metric("Recall@10", f"{benchmark_v2c_summary['recall_at_10']:.1%}")
                        d23.metric("Recall@20", f"{benchmark_v2c_summary['recall_at_20']:.1%}")
                        d24.metric("MRR", f"{benchmark_v2c_summary['mrr']:.3f}")

                        d25, d26, d27, d28 = st.columns(4)
                        d25.metric("Median rank", f"{benchmark_v2c_summary['median_rank']:.1f}")
                        d26.metric("Mean rank", f"{benchmark_v2c_summary['mean_rank']:.1f}")
                        d27.metric("Median class support", f"{benchmark_v2c_summary['median_class']:.2f}")
                        d28.metric("Median reaction support", f"{benchmark_v2c_summary['median_reaction']:.2f}")

                        d29, d30, d31, d32 = st.columns(4)
                        d29.metric(
                            "Hidden compounds with TYPES",
                            f"{benchmark_v2c_summary['types_hidden_fraction']:.1%}",
                        )
                        d30.metric(
                            "Hidden compounds with class",
                            f"{benchmark_v2c_summary['classified_hidden_fraction']:.1%}",
                        )
                        d31.metric(
                            "Hidden compounds with superclass",
                            f"{benchmark_v2c_summary['superclass_hidden_fraction']:.1%}",
                        )
                        d32.metric(
                            "Median chemical-transition support",
                            f"{benchmark_v2c_summary['median_transition']:.2f}",
                        )

                        with st.expander("v2c reaction-score decomposition", expanded=False):
                            reaction_diag = pd.DataFrame(
                                {
                                    "Component": [
                                        "SΔm",
                                        "Sdirection",
                                        "Schemical transition",
                                        "Sreaction context",
                                        "Final Sreaction",
                                    ],
                                    "Median": [
                                        benchmark_v2c_summary["median_mass"],
                                        benchmark_v2c_summary["median_direction"],
                                        benchmark_v2c_summary["median_transition"],
                                        benchmark_v2c_summary["median_reaction_context"],
                                        benchmark_v2c_summary["median_reaction"],
                                    ],
                                }
                            )
                            st.dataframe(
                                reaction_diag,
                                use_container_width=True,
                                hide_index=True,
                            )

                        st.markdown("##### Engine v2d performance")
                        e21, e22, e23, e24 = st.columns(4)
                        e21.metric("Recall@5", f"{benchmark_v2d_summary['recall_at_5']:.1%}")
                        e22.metric("Recall@10", f"{benchmark_v2d_summary['recall_at_10']:.1%}")
                        e23.metric("Recall@20", f"{benchmark_v2d_summary['recall_at_20']:.1%}")
                        e24.metric("MRR", f"{benchmark_v2d_summary['mrr']:.3f}")

                        e25, e26, e27, e28 = st.columns(4)
                        e25.metric("Median rank", f"{benchmark_v2d_summary['median_rank']:.1f}")
                        e26.metric("Mean rank", f"{benchmark_v2d_summary['mean_rank']:.1f}")
                        e27.metric("Median class support", f"{benchmark_v2d_summary['median_class']:.2f}")
                        e28.metric("Median reaction support", f"{benchmark_v2d_summary['median_reaction']:.2f}")

                        e29, e30, e31, e32 = st.columns(4)
                        e29.metric(
                            "Hidden compounds with TYPES",
                            f"{benchmark_v2d_summary['types_hidden_fraction']:.1%}",
                        )
                        e30.metric(
                            "Hidden compounds with class",
                            f"{benchmark_v2d_summary['classified_hidden_fraction']:.1%}",
                        )
                        e31.metric(
                            "Hidden compounds with superclass",
                            f"{benchmark_v2d_summary['superclass_hidden_fraction']:.1%}",
                        )
                        e32.metric(
                            "Median reaction availability",
                            f"{benchmark_v2d_summary['median_reaction_availability']:.2f}",
                        )

                        with st.expander("v2d evidence-state diagnostics", expanded=False):
                            state_diag = pd.DataFrame(
                                {
                                    "Chemical transition state": [
                                        "Compatible",
                                        "Partial",
                                        "Unknown",
                                        "Incompatible",
                                    ],
                                    "Fraction of trials": [
                                        benchmark_v2d_summary["compatible_transition_fraction"],
                                        benchmark_v2d_summary["partial_transition_fraction"],
                                        benchmark_v2d_summary["unknown_transition_fraction"],
                                        benchmark_v2d_summary["incompatible_transition_fraction"],
                                    ],
                                }
                            )
                            st.dataframe(
                                state_diag.style.format(
                                    {"Fraction of trials": "{:.1%}"}
                                ),
                                use_container_width=True,
                                hide_index=True,
                            )
                            st.caption(
                                "Unknown means insufficient ontology/reaction information. "
                                "It is intentionally distinct from incompatible."
                            )

                        candidate_universe = int(
                            benchmark_results["candidate_universe"].median()
                        )
                        random5 = random_recall_baseline(5, candidate_universe)
                        random10 = random_recall_baseline(10, candidate_universe)
                        random20 = random_recall_baseline(20, candidate_universe)

                        with st.expander(
                            "Compare with a random-ranking baseline",
                            expanded=False,
                        ):
                            baseline_table = pd.DataFrame(
                                {
                                    "Metric": [
                                        "Recall@5",
                                        "Recall@10",
                                        "Recall@20",
                                    ],
                                    "Biosynthetic Engine": [
                                        benchmark_summary["recall_at_5"],
                                        benchmark_summary["recall_at_10"],
                                        benchmark_summary["recall_at_20"],
                                    ],
                                    "Random ranking": [
                                        random5,
                                        random10,
                                        random20,
                                    ],
                                }
                            )
                            st.dataframe(
                                baseline_table.style.format(
                                    {
                                        "Biosynthetic Engine": "{:.2%}",
                                        "Random ranking": "{:.4%}",
                                    }
                                ),
                                use_container_width=True,
                                hide_index=True,
                            )
                            st.caption(
                                "The random baseline is the expected probability "
                                "that the hidden metabolite would appear within the "
                                "top-k positions under a uniformly random ranking."
                            )

                        comparison_keys = ["true_pathway", "true_pathway_id", "hidden_id"]
                        trial_comparison = benchmark_results.merge(
                            benchmark_v2a_results,
                            on=comparison_keys,
                            how="inner",
                            suffixes=("_v1", "_v2a"),
                        ).merge(
                            benchmark_v2b_results,
                            on=comparison_keys,
                            how="inner",
                            suffixes=("", "_v2bmerge"),
                        ).merge(
                            benchmark_v2c_results,
                            on=comparison_keys,
                            how="inner",
                            suffixes=("", "_v2cmerge"),
                        ).merge(
                            benchmark_v2d_results,
                            on=comparison_keys,
                            how="inner",
                            suffixes=("", "_v2dmerge"),
                        )
                        if not trial_comparison.empty:
                            trial_comparison["delta_rank_v2a_minus_v1"] = (
                                trial_comparison["rank_v2a"] - trial_comparison["rank"]
                            )
                            trial_comparison["rank_improvement"] = (
                                trial_comparison["rank"] - trial_comparison["rank_v2a"]
                            )
                            trial_comparison["rank_improvement_v2b"] = (
                                trial_comparison["rank"] - trial_comparison["rank_v2b"]
                            )
                            trial_comparison["rank_improvement_v2c"] = (
                                trial_comparison["rank"] - trial_comparison["rank_v2c"]
                            )
                            trial_comparison["rank_improvement_v2d"] = (
                                trial_comparison["rank"] - trial_comparison["rank_v2d"]
                            )

                            # Audit columns must reflect the classification actually
                            # used by the newest enriched engine, not stale v1 fields.
                            for field in [
                                "hidden_class",
                                "hidden_superclass",
                                "hidden_types",
                                "hidden_classification_source",
                            ]:
                                v2d_field = f"{field}_v2dmerge"
                                if v2d_field in trial_comparison.columns:
                                    trial_comparison[field] = trial_comparison[v2d_field]

                            st.markdown("##### Rank changes by trial")
                            compare_cols = [
                                "true_pathway", "hidden_name_v1",
                                "hidden_class", "hidden_superclass", "hidden_types",
                                "rank", "rank_v2a", "rank_v2b", "rank_v2c", "rank_v2d",
                                "rank_improvement", "rank_improvement_v2b",
                                "rank_improvement_v2c", "rank_improvement_v2d",
                                "similarity", "v2a_score", "v2b_score", "v2c_score", "v2d_score",
                                "v2a_class_score", "v2b_class_score", "v2c_class_score",
                                "v2a_transformation_score", "v2b_reaction_score",
                                "v2c_reaction_score", "v2c_mass_score",
                                "v2c_direction_score",
                                "v2c_chemical_transition_score",
                                "v2c_reaction_context_score",
                                "v2c_reaction_match",
                                "v2c_enzyme_match", "v2c_ec_match",
                                "v2d_class_score", "v2d_class_availability",
                                "v2d_class_state", "v2d_reaction_score",
                                "v2d_reaction_availability", "v2d_mass_score",
                                "v2d_direction_score",
                                "v2d_chemical_transition_score",
                                "v2d_chemical_transition_state",
                                "v2d_reaction_context_score",
                                "v2d_reaction_match",
                                "v2d_enzyme_match", "v2d_ec_match"
                            ]
                            compare_cols = [c for c in compare_cols if c in trial_comparison.columns]
                            st.dataframe(
                                trial_comparison[compare_cols].sort_values(
                                    "rank_improvement_v2d", ascending=False
                                ),
                                use_container_width=True,
                                hide_index=True,
                            )

                        st.markdown("##### Trial-level results")
                        display_columns = [
                            "trial",
                            "true_pathway",
                            "true_pathway_id",
                            "hidden_name",
                            "hidden_id",
                            "hidden_plantcyc_id",
                            "hidden_class",
                            "hidden_superclass",
                            "hidden_types",
                            "hidden_classification_source",
                            "hidden_pathway_memberships",
                            "nearest_visible_name",
                            "nearest_visible_class",
                            "nearest_visible_superclass",
                            "nearest_visible_types",
                            "similarity",
                            "predicted_relationship",
                            "mass_delta",
                            "rank",
                            "reciprocal_rank",
                            "rank_percentile",
                        ]
                        available_display_columns = [
                            column
                            for column in display_columns
                            if column in benchmark_results.columns
                        ]
                        st.dataframe(
                            benchmark_results[available_display_columns],
                            use_container_width=True,
                            hide_index=True,
                        )

                        if "true_pathway" in benchmark_results.columns:
                            st.markdown("##### Pathway-level performance")
                            pathway_summary = (
                                benchmark_results
                                .groupby(["true_pathway", "true_pathway_id"], dropna=False)
                                .agg(
                                    trials=("trial", "count"),
                                    recall_at_5=("recall_at_5", "mean"),
                                    recall_at_10=("recall_at_10", "mean"),
                                    recall_at_20=("recall_at_20", "mean"),
                                    mrr=("reciprocal_rank", "mean"),
                                    median_rank=("rank", "median"),
                                    median_similarity=("similarity", "median"),
                                )
                                .reset_index()
                                .sort_values(
                                    ["recall_at_10", "mrr", "median_rank"],
                                    ascending=[False, False, True],
                                )
                            )
                            st.dataframe(
                                pathway_summary,
                                use_container_width=True,
                                hide_index=True,
                            )

                        st.markdown("##### Benchmark export")
                        exv1, exv2, exv3, exv4, exv5, excmp = st.columns(6)
                        passive_download_button(exv1, 
                            "Engine v1 trials",
                            benchmark_results.to_csv(index=False).encode("utf-8"),
                            "plant_atlas_benchmark_engine_v1_trials.csv",
                            "text/csv",
                            use_container_width=True,
                            key="download_engine_v1_trials",
                        )
                        passive_download_button(exv2, 
                            "Engine v2a trials",
                            benchmark_v2a_results.to_csv(index=False).encode("utf-8"),
                            "plant_atlas_benchmark_engine_v2a_trials.csv",
                            "text/csv",
                            use_container_width=True,
                            key="download_engine_v2a_trials",
                        )
                        passive_download_button(exv3, 
                            "Engine v2b trials",
                            benchmark_v2b_results.to_csv(index=False).encode("utf-8"),
                            "plant_atlas_benchmark_engine_v2b_trials.csv",
                            "text/csv",
                            use_container_width=True,
                            key="download_engine_v2b_trials",
                        )
                        passive_download_button(exv4, 
                            "Engine v2c trials",
                            benchmark_v2c_results.to_csv(index=False).encode("utf-8"),
                            "plant_atlas_benchmark_engine_v2c_trials.csv",
                            "text/csv",
                            use_container_width=True,
                            key="download_engine_v2c_trials",
                        )
                        passive_download_button(exv5, 
                            "Engine v2d trials",
                            benchmark_v2d_results.to_csv(index=False).encode("utf-8"),
                            "plant_atlas_benchmark_engine_v2d_trials.csv",
                            "text/csv",
                            use_container_width=True,
                            key="download_engine_v2d_trials",
                        )
                        passive_download_button(excmp, 
                            "v1 vs v2a vs v2b vs v2c vs v2d",
                            trial_comparison.to_csv(index=False).encode("utf-8") if 'trial_comparison' in locals() else b"",
                            "plant_atlas_benchmark_v1_vs_v2a_vs_v2b_vs_v2c_vs_v2d.csv",
                            "text/csv",
                            use_container_width=True,
                            key="download_v1_v2a_comparison",
                        )


                        benchmark_settings = st.session_state.get(
                            "benchmark_settings",
                            {},
                        )

                        benchmark_summary_df = pd.DataFrame(
                            [
                                {
                                    "metric": key,
                                    "value": value,
                                }
                                for key, value in benchmark_summary.items()
                            ]
                        )

                        pathway_summary_export = pd.DataFrame()
                        if "true_pathway" in benchmark_results.columns:
                            pathway_summary_export = (
                                benchmark_results
                                .groupby(
                                    ["true_pathway", "true_pathway_id"],
                                    dropna=False,
                                )
                                .agg(
                                    trials=("trial", "count"),
                                    recall_at_5=("recall_at_5", "mean"),
                                    recall_at_10=("recall_at_10", "mean"),
                                    recall_at_20=("recall_at_20", "mean"),
                                    mrr=("reciprocal_rank", "mean"),
                                    median_rank=("rank", "median"),
                                    mean_rank=("rank", "mean"),
                                    median_similarity=("similarity", "median"),
                                    median_rank_percentile=(
                                        "rank_percentile",
                                        "median",
                                    ),
                                )
                                .reset_index()
                                .sort_values(
                                    ["recall_at_10", "mrr", "median_rank"],
                                    ascending=[False, False, True],
                                )
                            )

                        benchmark_settings_df = pd.DataFrame(
                            [
                                {
                                    "parameter": key,
                                    "value": value,
                                }
                                for key, value in benchmark_settings.items()
                            ]
                        )

                        baseline_v1_df = pd.DataFrame(
                            [
                                {"metric": key, "value": value}
                                for key, value in BASELINE_V1.items()
                            ]
                        )

                        bx1, bx2, bx3, bx4, bx5 = st.columns(5)

                        passive_download_button(bx1, 
                            "Trial results CSV",
                            benchmark_results.to_csv(index=False).encode("utf-8"),
                            "plant_atlas_benchmark_trials.csv",
                            "text/csv",
                            use_container_width=True,
                            key="download_benchmark_trials",
                        )

                        passive_download_button(bx2, 
                            "Global summary CSV",
                            benchmark_summary_df.to_csv(index=False).encode("utf-8"),
                            "plant_atlas_benchmark_summary.csv",
                            "text/csv",
                            use_container_width=True,
                            key="download_benchmark_summary",
                        )

                        passive_download_button(bx3, 
                            "Pathway summary CSV",
                            (
                                pathway_summary_export.to_csv(index=False).encode("utf-8")
                                if not pathway_summary_export.empty
                                else b""
                            ),
                            "plant_atlas_benchmark_pathways.csv",
                            "text/csv",
                            use_container_width=True,
                            disabled=pathway_summary_export.empty,
                            key="download_benchmark_pathways",
                        )

                        passive_download_button(bx4, 
                            "Settings CSV",
                            benchmark_settings_df.to_csv(index=False).encode("utf-8"),
                            "plant_atlas_benchmark_settings.csv",
                            "text/csv",
                            use_container_width=True,
                            key="download_benchmark_settings",
                        )

                        passive_download_button(bx5, 
                            "Frozen v1 baseline",
                            baseline_v1_df.to_csv(index=False).encode("utf-8"),
                            "plant_atlas_benchmark_v1_baseline.csv",
                            "text/csv",
                            use_container_width=True,
                            key="download_benchmark_v1_baseline",
                        )

                        with st.expander(
                            "What is included in each benchmark export?",
                            expanded=False,
                        ):
                            st.markdown(
                                """
- **Trial results CSV** — one row per masked-metabolite trial, including the true PlantCyc pathway, hidden compound metadata, nearest visible pathway compound, similarity, inferred transformation, rank, Recall@k fields, and rank percentile.
- **Global summary CSV** — overall Recall@5, Recall@10, Recall@20, MRR, mean/median rank, median similarity, and number of pathways tested.
- **Pathway summary CSV** — benchmark performance aggregated independently for each PlantCyc pathway.
- **Settings CSV** — pathway selection, number of trials, random seed, Morgan radius, fingerprint size, and database size used for that run.
- **Frozen v1 baseline** — the fixed Structural Engine v1 metrics retained for future v1-versus-v2 comparison.
                                """
                            )

                        with st.expander(
                            "How to interpret these results",
                            expanded=False,
                        ):
                            st.markdown(
                                """
A strong Biosynthetic Engine should recover masked pathway metabolites near the top of the candidate ranking.

For development, these values should be treated as the **baseline performance of the current structural engine**, now measured against the correct pathway-specific PlantCyc gold standard.

Each CSV row preserves the true PlantCyc pathway, pathway ID, raw PlantCyc
`TYPES`, compound class, superclass, classification provenance, and all pathway
memberships available for the hidden metabolite.

When explicit `class` / `superclass` fields are absent, the Atlas fills `class`
from the direct PlantCyc `TYPES` parent. Broad `superclass` values may be inferred
from PlantCyc TYPES/pathway keywords and are explicitly marked as **Atlas heuristic**.

In the next stage we can replace or augment the ranking score with:

- molecular-formula compatibility;
- directional elemental transformations;
- pathway topology;
- chemical class/superclass context;
- taxonomic occurrence;
- MS/MS evidence.

Running the same benchmark after each change will show whether the added chemistry actually improves recovery rather than merely making the network more complex.
                                """
                            )

            except Exception as exc:
                st.error("The legacy benchmark could not be completed.")
                st.exception(exc)

        st.divider()
        st.markdown("#### Engine v3 — Biosynthetic Plausibility Benchmark")
        st.caption(
            "This benchmark tests the current scientific question directly: "
            "can Engine v3 distinguish a true biosynthetic annotation from "
            "structurally plausible but biosynthetically unrelated alternatives?"
        )

        with st.expander("How the Engine v3 benchmark works", expanded=False):
            st.markdown(
                """
For each trial, the benchmark selects a real **PlantCyc pathway** and treats most
of its compounds as the simulated **Detected in study** context.

One true pathway compound is then presented as the **positive annotation**.
The benchmark also selects **hard structural decoys**: compounds with high
Morgan/Tanimoto similarity to the observed context, but which are excluded if
they belong to the gold-standard pathway or are directly connected to the
visible context by a curated PlantCyc reaction.

Engine v3 scores the true annotation and the decoys using only:

- **curated reaction support**;
- **co-detected pathway support**;
- **curated-network context**;
- **structural context** as supporting evidence.

`class`, `superclass`, and `PlantCyc TYPES` are exported for interpretation but
are **not used in the v3 score**.

**Primary metrics**

- **AUROC** — probability that a true biosynthetic annotation scores above a hard decoy.
- **AUPRC** — precision-recall performance; useful because each trial contains many more decoys than positives.
- **Top-1 accuracy** — fraction of trials in which the true annotation receives the highest score.
- **Top-3 accuracy** — fraction in which it is among the three highest-scoring candidates.
- **Median true rank** — typical rank of the correct annotation within its hard-decoy challenge set.
- **Score margin** — true-annotation score minus the strongest decoy score.

This benchmark is intentionally separate from the legacy masked-metabolite
ranking benchmark because it evaluates a different question: **biosynthetic
plausibility rather than database-wide metabolite retrieval**.
                """
            )

        with st.expander("Level 1 benchmark stages", expanded=False):
            st.markdown(
                """
**1. Choose a gold-standard pathway** — a real PlantCyc pathway is selected.

**2. Mask one true compound** — the compound is temporarily removed from the
simulated observed context.

**3. Create hard structural decoys** — compounds with high structural similarity
to the visible pathway context are selected, while obvious gold-pathway and direct
reaction neighbors are excluded.

**4. Score all alternatives** — Engine v3 evaluates reaction, pathway, network,
and structural context. Chemical class is not used.

**5. Rank the true annotation** — Top-1, Top-3, AUROC, AUPRC, true rank, and
score margin quantify whether biosynthetic context adds information beyond
structural similarity.
                """
            )

        if curated_edges.empty:
            st.info("No PlantCyc curated edges are available for the v3 benchmark.")
        else:
            v3c1, v3c2, v3c3 = st.columns(3)
            v3_trials = v3c1.number_input(
                "Maximum v3 trials",
                min_value=5,
                max_value=200,
                value=20,
                step=5,
                key="v3_benchmark_max_trials_widget",
            )
            v3_decoys = v3c2.number_input(
                "Hard structural decoys per trial",
                min_value=5,
                max_value=100,
                value=20,
                step=5,
                key="v3_benchmark_decoys_widget",
            )
            v3_seed = v3c3.number_input(
                "v3 random seed",
                min_value=0,
                max_value=999999,
                value=42,
                step=1,
                key="v3_benchmark_seed_widget",
            )

            pathway_options_v3 = ["All curated pathways"]
            if "pathway" in curated_edges.columns:
                pathway_options_v3 += sorted(
                    x for x in curated_edges["pathway"]
                    .fillna("").astype(str).str.strip().unique().tolist()
                    if x
                )
            v3_pathway = st.selectbox(
                "Gold-standard pathway for v3",
                pathway_options_v3,
                key="v3_benchmark_pathway_widget",
            )

            run_v3_clicked = st.button(
                "Run Engine v3 plausibility benchmark",
                type="primary",
                key="run_v3_plausibility_benchmark",
            )
            current_v3_run_signature = _stable_run_signature(
                v3_pathway, int(v3_trials), int(v3_decoys), int(v3_seed), radius, n_bits
            )
            if (
                run_v3_clicked
                and st.session_state.get("v3_benchmark_run_signature") == current_v3_run_signature
                and "v3_benchmark_candidates" in st.session_state
            ):
                st.info("This Engine v3 benchmark has already been run with the current settings. Reusing stored results.")
                run_v3_clicked = False
            if run_v3_clicked:
                try:
                    with st.spinner(
                        "Building hard-decoy challenges and evaluating Engine v3…"
                    ):
                        v3_chemistry, v3_fingerprints = prepare_chemistry(
                            compounds.to_json(orient="split"),
                            radius,
                            n_bits,
                        )
                        v3_resolved = resolve_curated_edges_for_benchmark(
                            curated_edges.copy(),
                            v3_chemistry,
                        )
                        (
                            v3_candidate_results,
                            v3_trial_results,
                            v3_summary,
                        ) = biosynthetic_plausibility_benchmark_v3(
                            chemistry=v3_chemistry,
                            fingerprints=v3_fingerprints,
                            resolved_edges=v3_resolved,
                            pathway_name=v3_pathway,
                            max_trials=int(v3_trials),
                            decoys_per_trial=int(v3_decoys),
                            random_seed=int(v3_seed),
                            plantcyc_reference=plantcyc_compounds,
                        )

                    st.session_state["v3_benchmark_candidates"] = v3_candidate_results
                    st.session_state["v3_benchmark_trials"] = v3_trial_results
                    st.session_state["v3_benchmark_summary"] = v3_summary
                    st.session_state["v3_benchmark_settings"] = {
                        "pathway": v3_pathway,
                        "max_trials": int(v3_trials),
                        "decoys_per_trial": int(v3_decoys),
                        "random_seed": int(v3_seed),
                        "class_used_in_score": False,
                    }
                    st.session_state["v3_benchmark_run_signature"] = current_v3_run_signature
                    st.session_state.pop("_benchmark_zip_snapshot_signature", None)
                    st.session_state.pop("_complete_zip_snapshot_signature", None)
                except Exception as exc:
                    st.error("The Engine v3 benchmark could not be completed.")
                    st.exception(exc)

            if (
                "v3_benchmark_candidates" in st.session_state
                and "v3_benchmark_trials" in st.session_state
                and "v3_benchmark_summary" in st.session_state
            ):
                v3_candidate_results = st.session_state["v3_benchmark_candidates"]
                v3_trial_results = st.session_state["v3_benchmark_trials"]
                v3_summary = st.session_state["v3_benchmark_summary"]

                st.markdown("##### Engine v3 benchmark performance")
                a1, a2, a3, a4 = st.columns(4)
                a1.metric("AUROC", f"{v3_summary['auroc']:.3f}")
                a2.metric("AUPRC", f"{v3_summary['auprc']:.3f}")
                a3.metric("Top-1 accuracy", f"{v3_summary['top1_accuracy']:.1%}")
                a4.metric("Top-3 accuracy", f"{v3_summary['top3_accuracy']:.1%}")

                b1, b2, b3, b4 = st.columns(4)
                b1.metric("Median true rank", f"{v3_summary['median_true_rank']:.1f}")
                b2.metric("Median score margin", f"{v3_summary['median_score_margin']:.3f}")
                b3.metric("True median score", f"{v3_summary['positive_median_score']:.3f}")
                b4.metric("Decoy median score", f"{v3_summary['decoy_median_score']:.3f}")

                c1, c2, c3 = st.columns(3)
                c1.metric("Trials", int(v3_summary["trials"]))
                c2.metric("Pathways tested", int(v3_summary["pathways_tested"]))
                c3.metric(
                    "Median hard-decoy similarity",
                    f"{v3_summary['median_decoy_similarity']:.3f}",
                )

                with st.expander("Trial-level v3 results", expanded=True):
                    st.dataframe(
                        v3_trial_results.sort_values(
                            ["true_rank", "score_margin"],
                            ascending=[True, False],
                        ),
                        use_container_width=True,
                        hide_index=True,
                    )

                with st.expander(
                    "Candidate-level positive vs hard-decoy results",
                    expanded=False,
                ):
                    st.dataframe(
                        v3_candidate_results.sort_values(
                            ["trial", "v3_score"],
                            ascending=[True, False],
                        ),
                        use_container_width=True,
                        hide_index=True,
                    )

                d1, d2 = st.columns(2)
                passive_download_button(d1, 
                    "Download v3 trial summary",
                    v3_trial_results.to_csv(index=False).encode("utf-8"),
                    "plant_atlas_engine_v3_benchmark_trials.csv",
                    "text/csv",
                    use_container_width=True,
                    key="download_v3_benchmark_trials",
                )
                passive_download_button(d2, 
                    "Download v3 candidate-level results",
                    v3_candidate_results.to_csv(index=False).encode("utf-8"),
                    "plant_atlas_engine_v3_benchmark_candidates.csv",
                    "text/csv",
                    use_container_width=True,
                    key="download_v3_benchmark_candidates",
                )

                with st.expander("How to interpret v3 performance", expanded=False):
                    st.markdown(
                        """
The most important comparison is **true annotation vs hard structural decoy**.

A useful v3 engine should show:

- AUROC and AUPRC clearly above chance;
- high Top-1 / Top-3 accuracy;
- a median true rank close to 1;
- a positive median score margin;
- separation driven mainly by reaction/pathway/network evidence rather than by class identity.

Hard decoys are deliberately selected for structural similarity. Therefore,
good performance means the engine is adding **biosynthetic information beyond
molecular resemblance alone**.
                        """
                    )

        st.divider()
        st.markdown(
            "#### Engine v3 Benchmark Level 2 — Biosynthetic Adversarial Decoys"
        )
        st.caption(
            "Level 2 deliberately keeps biosynthetically plausible alternatives "
            "in the challenge set. The question is no longer simply whether a "
            "candidate is biosynthetically possible, but whether the proposed "
            "annotation is the most coherent explanation of the observed context."
        )

        with st.expander(
            "How the Level 2 adversarial benchmark works",
            expanded=False,
        ):
            st.markdown(
                """
Each trial uses the same masked **true pathway compound** as the positive
annotation, but replaces easy negatives with two difficult alternative types:

**1. Biosynthetic-neighbor decoy**

A compound directly connected by a curated PlantCyc reaction to at least one
visible context metabolite, but outside the gold-standard pathway.

This alternative may be biologically plausible. The Engine must decide whether
the true annotation fits the **complete study context better**.

**2. Pathway decoy**

A compound outside the gold-standard pathway that nevertheless shares another
curated pathway context with one or more visible metabolites. When needed,
second-shell curated-network compounds are used to keep the challenge difficult.

Within each adversarial category, compounds with the highest structural
similarity to the visible context are selected first.

`class`, `superclass`, and `TYPES` remain descriptive only and are not used in
the v3 score.

Because these alternatives can themselves be biosynthetically plausible,
Level 2 metrics should be interpreted as **annotation prioritization under
biosynthetic ambiguity**, not as simple true-vs-biologically-false classification.
                """
            )

        with st.expander("Level 2 benchmark stages", expanded=False):
            st.markdown(
                """
**1. Build the observed biosynthetic context**

The visible compounds from a real PlantCyc pathway simulate the compounds already
observed in a study.

**2. Hide the true annotation**

One pathway compound becomes the gold-standard annotation that the Engine should
prioritize.

**3. Add biosynthetic-neighbor decoys**

These are direct curated neighbors of observed compounds but are outside the
gold-standard pathway. They may be genuinely plausible metabolites.

**4. Add pathway decoys**

These compounds occupy alternative curated pathway/network contexts related to the
observed compounds. They test whether the Engine simply rewards pathway association.

**5. Compare local support with global coherence**

The original v3 score rewards the strongest reaction/pathway/network connections.
Engine **v3.1** additionally asks how much of the *entire observed context* the
candidate explains.

**6. Diagnose failures**

A negative score margin means an adversarial alternative outranked the masked
gold-standard compound under the benchmark score. Because adversarial decoys can themselves be biosynthetically plausible, this is a prioritization failure for that trial—not proof that the alternative is biologically false. These cases identify where additional biological or experimental evidence may be needed.
                """
            )

        with st.expander("What is Global Context Coherence (v3.1)?", expanded=False):
            st.markdown(
                """
A candidate should not receive maximal confidence simply because it has one excellent
biosynthetic connection.

Engine v3.1 therefore calculates:

- **Direct reaction coverage** — fraction of observed context compounds directly
  connected to the candidate by curated reactions.
- **Pathway coverage** — fraction sharing at least one curated pathway with the candidate.
- **Network coverage** — average support obtained from curated-network distances to
  *all* observed context compounds.

These are combined into:

`Global context coherence = 0.35 × reaction coverage + 0.30 × pathway coverage + 0.35 × network coverage`

The frozen v3.1 score used by this implementation is:

`0.25 reaction + 0.20 pathway + 0.15 nearest-network + 0.25 global coherence + 0.15 structure`

This does not assume that every observed metabolite lies in one linear pathway.
It asks whether the candidate provides a broader explanation of the observed
biosynthetic neighborhood.
                """
            )

        if curated_edges.empty:
            st.info(
                "No PlantCyc curated edges are available for the Level 2 benchmark."
            )
        else:
            l2c1, l2c2, l2c3, l2c4 = st.columns(4)
            l2_trials = l2c1.number_input(
                "Maximum Level 2 trials",
                min_value=5,
                max_value=200,
                value=20,
                step=5,
                key="v3_l2_max_trials_widget",
            )
            l2_pathway_decoys = l2c2.number_input(
                "Pathway decoys / trial",
                min_value=0,
                max_value=50,
                value=10,
                step=5,
                key="v3_l2_pathway_decoys_widget",
            )
            l2_neighbor_decoys = l2c3.number_input(
                "Neighbor decoys / trial",
                min_value=0,
                max_value=50,
                value=10,
                step=5,
                key="v3_l2_neighbor_decoys_widget",
            )
            l2_seed = l2c4.number_input(
                "Level 2 random seed",
                min_value=0,
                max_value=999999,
                value=42,
                step=1,
                key="v3_l2_seed_widget",
            )

            l2_pathway_options = ["All curated pathways"]
            if "pathway" in curated_edges.columns:
                l2_pathway_options += sorted(
                    x
                    for x in curated_edges["pathway"]
                    .fillna("")
                    .astype(str)
                    .str.strip()
                    .unique()
                    .tolist()
                    if x
                )

            l2_pathway = st.selectbox(
                "Gold-standard pathway for Level 2",
                l2_pathway_options,
                key="v3_l2_pathway_widget",
            )

            run_l2_clicked = st.button(
                "Run Level 2 adversarial benchmark",
                type="primary",
                key="run_v3_l2_benchmark",
            )
            current_l2_run_signature = _stable_run_signature(
                l2_pathway, int(l2_trials), int(l2_pathway_decoys),
                int(l2_neighbor_decoys), int(l2_seed), radius, n_bits
            )
            if (
                run_l2_clicked
                and st.session_state.get("v3_l2_run_signature") == current_l2_run_signature
                and "v3_l2_candidates" in st.session_state
            ):
                st.info("This Level 2 adversarial benchmark has already been run with the current settings. Reusing stored results.")
                run_l2_clicked = False
            if run_l2_clicked:
                try:
                    with st.spinner(
                        "Building biosynthetic adversarial alternatives…"
                    ):
                        l2_chemistry, l2_fingerprints = prepare_chemistry(
                            compounds.to_json(orient="split"),
                            radius,
                            n_bits,
                        )
                        l2_resolved = resolve_curated_edges_for_benchmark(
                            curated_edges.copy(),
                            l2_chemistry,
                        )
                        (
                            l2_candidates,
                            l2_trials_df,
                            l2_type_summary,
                            l2_summary,
                        ) = biosynthetic_adversarial_benchmark_v3(
                            chemistry=l2_chemistry,
                            fingerprints=l2_fingerprints,
                            resolved_edges=l2_resolved,
                            pathway_name=l2_pathway,
                            max_trials=int(l2_trials),
                            pathway_decoys_per_trial=int(
                                l2_pathway_decoys
                            ),
                            neighbor_decoys_per_trial=int(
                                l2_neighbor_decoys
                            ),
                            random_seed=int(l2_seed),
                            plantcyc_reference=plantcyc_compounds,
                        )

                    st.session_state[
                        "v3_l2_candidates"
                    ] = l2_candidates
                    st.session_state[
                        "v3_l2_trials_df"
                    ] = l2_trials_df
                    st.session_state[
                        "v3_l2_type_summary"
                    ] = l2_type_summary
                    st.session_state[
                        "v3_l2_summary"
                    ] = l2_summary
                    st.session_state[
                        "v3_l2_settings"
                    ] = {
                        "pathway": l2_pathway,
                        "max_trials": int(l2_trials),
                        "pathway_decoys_per_trial": int(
                            l2_pathway_decoys
                        ),
                        "neighbor_decoys_per_trial": int(
                            l2_neighbor_decoys
                        ),
                        "random_seed": int(l2_seed),
                        "class_used_in_score": False,
                    }
                    st.session_state["v3_l2_run_signature"] = current_l2_run_signature
                    st.session_state.pop("_benchmark_zip_snapshot_signature", None)
                    st.session_state.pop("_complete_zip_snapshot_signature", None)

                except Exception as exc:
                    st.error(
                        "The Engine v3 Level 2 benchmark could not be completed."
                    )
                    st.exception(exc)

            if (
                "v3_l2_candidates" in st.session_state
                and "v3_l2_trials_df" in st.session_state
                and "v3_l2_type_summary" in st.session_state
                and "v3_l2_summary" in st.session_state
            ):
                l2_candidates = st.session_state[
                    "v3_l2_candidates"
                ]
                l2_trials_df = st.session_state[
                    "v3_l2_trials_df"
                ]
                l2_type_summary = st.session_state[
                    "v3_l2_type_summary"
                ]
                l2_summary = st.session_state[
                    "v3_l2_summary"
                ]

                st.markdown("##### Engine v3 baseline vs Engine v3.1")

                has_v31_results = all(
                    key in l2_summary
                    for key in [
                        "v31_challenge_auroc",
                        "v31_challenge_auprc",
                        "v31_top1_accuracy",
                        "v31_top3_accuracy",
                        "v31_median_true_rank",
                        "v31_negative_margin_fraction",
                    ]
                )

                if not has_v31_results:
                    st.info(
                        "These Level 2 results were generated by an older app version. "
                        "Run the Level 2 adversarial benchmark again to calculate "
                        "Engine v3.1 Global Context Coherence metrics."
                    )

                if has_v31_results:
                    l2_comparison = pd.DataFrame(
                        {
                            "Metric": [
                                "Challenge AUROC",
                                "Challenge AUPRC",
                                "Top-1 accuracy",
                                "Top-3 accuracy",
                                "Median true rank",
                                "Negative-margin fraction",
                            ],
                            "v3 baseline": [
                                l2_summary["challenge_auroc"],
                                l2_summary["challenge_auprc"],
                                l2_summary["top1_accuracy"],
                                l2_summary["top3_accuracy"],
                                l2_summary["median_true_rank"],
                                l2_summary["negative_margin_fraction"],
                            ],
                            "v3.1 global coherence": [
                                l2_summary["v31_challenge_auroc"],
                                l2_summary["v31_challenge_auprc"],
                                l2_summary["v31_top1_accuracy"],
                                l2_summary["v31_top3_accuracy"],
                                l2_summary["v31_median_true_rank"],
                                l2_summary["v31_negative_margin_fraction"],
                            ],
                        }
                    )
                    l2_comparison["Delta"] = (
                        l2_comparison["v3.1 global coherence"]
                        - l2_comparison["v3 baseline"]
                    )
                    st.dataframe(
                        l2_comparison,
                        use_container_width=True,
                        hide_index=True,
                    )

                with st.expander("Frozen Level 2 baseline", expanded=False):
                    st.markdown(
                        f"""
**{V3_LEVEL2_BASELINE['label']}**

| Metric | Frozen result |
|---|---:|
| AUROC | {V3_LEVEL2_BASELINE['challenge_auroc']:.3f} |
| AUPRC | {V3_LEVEL2_BASELINE['challenge_auprc']:.3f} |
| Top-1 accuracy | {V3_LEVEL2_BASELINE['top1_accuracy']:.1%} |
| Top-3 accuracy | {V3_LEVEL2_BASELINE['top3_accuracy']:.1%} |
| Median true rank | {V3_LEVEL2_BASELINE['median_true_rank']:.1f} |
| Negative-margin fraction | {V3_LEVEL2_BASELINE['negative_margin_fraction']:.1%} |

These values are retained as the pre-global-coherence Level 2 reference.
                        """
                    )

                st.markdown("##### Level 2 performance — v3 baseline")

                m1, m2, m3, m4 = st.columns(4)
                m1.metric(
                    "Challenge AUROC",
                    f"{l2_summary['challenge_auroc']:.3f}",
                )
                m2.metric(
                    "Challenge AUPRC",
                    f"{l2_summary['challenge_auprc']:.3f}",
                )
                m3.metric(
                    "Top-1 accuracy",
                    f"{l2_summary['top1_accuracy']:.1%}",
                )
                m4.metric(
                    "Top-3 accuracy",
                    f"{l2_summary['top3_accuracy']:.1%}",
                )

                n1, n2, n3, n4 = st.columns(4)
                n1.metric(
                    "Median true rank",
                    f"{l2_summary['median_true_rank']:.1f}",
                )
                n2.metric(
                    "Median score margin",
                    f"{l2_summary['median_score_margin']:.3f}",
                )
                n3.metric(
                    "True median score",
                    f"{l2_summary['positive_median_score']:.3f}",
                )
                n4.metric(
                    "Adversarial median score",
                    f"{l2_summary['adversarial_median_score']:.3f}",
                )

                o1, o2, o3, o4 = st.columns(4)
                o1.metric(
                    "Trials",
                    int(l2_summary["trials"]),
                )
                o2.metric(
                    "Pathways tested",
                    int(l2_summary["pathways_tested"]),
                )
                o3.metric(
                    "Median adversarial similarity",
                    f"{l2_summary['median_adversarial_similarity']:.3f}",
                )
                o4.metric(
                    "Trials with negative margin",
                    f"{l2_summary['negative_margin_fraction']:.1%}",
                )

                if has_v31_results:
                    st.markdown("##### Level 2 performance — Engine v3.1")
                    p1, p2, p3, p4 = st.columns(4)
                    p1.metric(
                        "Challenge AUROC",
                        f"{l2_summary['v31_challenge_auroc']:.3f}",
                    )
                    p2.metric(
                        "Challenge AUPRC",
                        f"{l2_summary['v31_challenge_auprc']:.3f}",
                    )
                    p3.metric(
                        "Top-1 accuracy",
                        f"{l2_summary['v31_top1_accuracy']:.1%}",
                    )
                    p4.metric(
                        "Top-3 accuracy",
                        f"{l2_summary['v31_top3_accuracy']:.1%}",
                    )

                    p5, p6, p7, p8 = st.columns(4)
                    p5.metric(
                        "Median true rank",
                        f"{l2_summary['v31_median_true_rank']:.1f}",
                    )
                    p6.metric(
                        "Median score margin",
                        f"{l2_summary['v31_median_score_margin']:.3f}",
                    )
                    p7.metric(
                        "Adversarial median score",
                        f"{l2_summary['v31_adversarial_median_score']:.3f}",
                    )
                    p8.metric(
                        "Trials with negative margin",
                        f"{l2_summary['v31_negative_margin_fraction']:.1%}",
                    )

                st.markdown(
                    "##### Performance by adversarial alternative"
                )
                type_format = {
                    "true_win_rate": "{:.1%}",
                    "tie_rate": "{:.1%}",
                    "median_margin": "{:.3f}",
                    "mean_margin": "{:.3f}",
                    "median_decoy_score": "{:.3f}",
                }
                if has_v31_results:
                    type_format.update(
                        {
                            "true_win_rate_v31": "{:.1%}",
                            "median_margin_v31": "{:.3f}",
                            "mean_margin_v31": "{:.3f}",
                            "median_decoy_score_v31": "{:.3f}",
                        }
                    )
                st.dataframe(
                    l2_type_summary.style.format(type_format),
                    use_container_width=True,
                    hide_index=True,
                )

                with st.expander("How to read the Level 2 metrics", expanded=False):
                    st.markdown(
                        """
- **Challenge AUROC**: probability that a true annotation scores above an adversarial alternative.
- **Challenge AUPRC**: precision-recall performance when positives are rarer than decoys.
- **Top-1 accuracy**: fraction of trials where the true annotation is ranked first.
- **Top-3 accuracy**: fraction where it remains among the three best explanations.
- **Median true rank**: typical position of the true annotation.
- **Score margin**: true score minus the strongest adversarial score.
- **Negative-margin fraction**: fraction of trials in which an adversarial candidate actually outranks the true annotation.
- **True-win rate by adversarial type**: reveals whether direct biosynthetic neighbors or alternative pathway candidates are harder to discriminate.
                        """
                    )

                with st.expander(
                    "Level 2 trial-level results",
                    expanded=True,
                ):
                    st.dataframe(
                        l2_trials_df.sort_values(
                            ["true_rank", "score_margin"],
                            ascending=[True, False],
                        ),
                        use_container_width=True,
                        hide_index=True,
                    )

                with st.expander(
                    "Level 2 candidate-level results",
                    expanded=False,
                ):
                    sort_cols = (
                        ["trial", "v31_score", "v3_score"]
                        if "v31_score" in l2_candidates.columns
                        else ["trial", "v3_score"]
                    )
                    sort_asc = (
                        [True, False, False]
                        if "v31_score" in l2_candidates.columns
                        else [True, False]
                    )
                    st.dataframe(
                        l2_candidates.sort_values(
                            sort_cols,
                            ascending=sort_asc,
                        ),
                        use_container_width=True,
                        hide_index=True,
                    )

                if has_v31_results:
                    failure_diagnostics = diagnose_v31_negative_margin_trials(
                        l2_candidates,
                        l2_trials_df,
                    )

                    st.markdown("##### v3.1 Failure Diagnostics")

                    with st.expander(
                        "How the failure diagnostic works",
                        expanded=False,
                    ):
                        st.markdown(
                            """
This section analyzes only trials in which the strongest adversarial alternative
received a higher **v3.1 score** than the true annotation.

For each failed trial, the Atlas compares the true annotation with the strongest
adversary and decomposes the score into:

- **Reaction advantage** — stronger direct curated-reaction support.
- **Pathway advantage** — broader pathway overlap with the observed context.
- **Nearest-network advantage** — a stronger local network connection.
- **Global-context advantage** — better coverage of the complete observed context.
- **Structural advantage** — stronger Morgan/Tanimoto similarity.

`Dominant advantage` identifies the component that contributes most to the
adversary's score advantage after applying the current v3.1 weights.

A trial is marked **Likely biosynthetic ambiguity** only when the score difference
is small and both candidates have strong global-context support. This means the
current biosynthetic knowledge alone may not be sufficient to distinguish the
two annotations; it does not mean that both compounds were experimentally detected.
                            """
                        )

                    if failure_diagnostics.empty:
                        st.success(
                            "No negative-margin v3.1 trials were found in this run."
                        )
                    else:
                        f1, f2, f3 = st.columns(3)
                        f1.metric(
                            "Negative-margin trials",
                            len(failure_diagnostics),
                        )
                        f2.metric(
                            "Likely biosynthetic ambiguities",
                            int(
                                failure_diagnostics[
                                    "likely_biosynthetic_ambiguity"
                                ].sum()
                            ),
                        )
                        f3.metric(
                            "Most common dominant advantage",
                            str(
                                failure_diagnostics[
                                    "dominant_advantage"
                                ].mode().iloc[0]
                            ),
                        )

                        display_cols = [
                            "trial",
                            "true_pathway",
                            "true_name",
                            "adversarial_name",
                            "adversarial_type",
                            "score_margin_v31",
                            "dominant_advantage",
                            "likely_biosynthetic_ambiguity",
                            "interpretation",
                            "delta_reaction",
                            "delta_pathway",
                            "delta_nearest_network",
                            "delta_global_context",
                            "delta_structure",
                        ]
                        st.dataframe(
                            failure_diagnostics[display_cols],
                            use_container_width=True,
                            hide_index=True,
                        )

                        with st.expander(
                            "Detailed evidence decomposition",
                            expanded=False,
                        ):
                            st.dataframe(
                                failure_diagnostics,
                                use_container_width=True,
                                hide_index=True,
                            )

                        passive_download_button(st, 
                            "Download v3.1 failure diagnostics",
                            failure_diagnostics.to_csv(
                                index=False
                            ).encode("utf-8"),
                            "plant_atlas_v31_failure_diagnostics.csv",
                            "text/csv",
                            use_container_width=True,
                            key="download_v31_failure_diagnostics",
                        )

                x1, x2, x3 = st.columns(3)
                passive_download_button(x1, 
                    "Download Level 2 trials",
                    l2_trials_df.to_csv(
                        index=False
                    ).encode("utf-8"),
                    "plant_atlas_v3_level2_trials.csv",
                    "text/csv",
                    use_container_width=True,
                    key="download_v3_l2_trials",
                )
                passive_download_button(x2, 
                    "Download Level 2 candidates",
                    l2_candidates.to_csv(
                        index=False
                    ).encode("utf-8"),
                    "plant_atlas_v3_level2_candidates.csv",
                    "text/csv",
                    use_container_width=True,
                    key="download_v3_l2_candidates",
                )
                passive_download_button(x3, 
                    "Download Level 2 type summary",
                    l2_type_summary.to_csv(
                        index=False
                    ).encode("utf-8"),
                    "plant_atlas_v3_level2_decoy_types.csv",
                    "text/csv",
                    use_container_width=True,
                    key="download_v3_l2_type_summary",
                )

                with st.expander(
                    "When should benchmark optimization stop?",
                    expanded=False,
                ):
                    st.markdown(
                        """
The benchmark is a **development instrument**, not the final scientific product.

A reasonable stopping point for this phase is reached when:

1. **Level 1 remains strong** — structural hard decoys are reliably separated.
2. **Level 2 is stable and useful** — adversarial biosynthetic alternatives are
   prioritized with good discrimination, without requiring repeated manual tuning.
3. **Residual failures are interpretable** — remaining negative-margin trials can
   be explained as specific evidence limitations or genuine biosynthetic ambiguity.
4. **No obvious information leakage remains** — the benchmark does not simply
   recover PlantCyc membership by construction.
5. **The same fixed parameters perform consistently across repeated seeds and a
   larger pathway sample.**

At that point, further optimization against PlantCyc risks overfitting the benchmark.

The next validation target should then be **experimental study annotations**:
apply the fixed Engine to real LC–MS/GC–MS annotation sets, inspect whether
biosynthetic support agrees with expert interpretation, identify suspicious
annotations, and compare the Atlas assessment with independent experimental
evidence such as MS/MS, authentic standards, retention behavior, taxonomic
occurrence, and known chemistry of the organism.

Benchmark results should continue to be reported as method validation, but model
development should be driven primarily by experimental cases after this gate.
                        """
                    )

                with st.expander(
                    "How to interpret Level 2",
                    expanded=False,
                ):
                    st.markdown(
                        """
Level 2 is expected to be **substantially harder than Level 1**.

The most useful diagnostics are:

- **Top-1 accuracy** — how often the true annotation remains the best explanation;
- **negative-margin fraction** — how often an adversarial alternative actually outranks the true annotation;
- **true-win rate by challenge type** — whether pathway decoys or direct biosynthetic neighbors are more difficult;
- **score margin** — how confidently the Engine distinguishes the true annotation from its strongest plausible alternative.

A drop from Level 1 is not automatically a failure. It reveals the kinds of
biosynthetic ambiguity that the current Engine does not yet resolve.

Compare **v3 baseline** with **v3.1 Global Context Coherence**. An improvement in
Top-1 accuracy or a reduction in negative-margin trials would indicate that
considering the complete observed metabolite set helps resolve cases where a
single biosynthetic neighbor previously received too much weight.

In particular, a **biosynthetic-neighbor decoy** can be a genuinely plausible
metabolite. If it outranks the gold-standard annotation, the next question is
which additional evidence — pathway topology, organism/taxonomy, reaction
direction, enzyme context, MS/MS, retention behavior, or other experimental
information — would discriminate between the alternatives.
                        """
                    )


    with tabs[6]:
        st.divider()
        st.markdown("#### Download complete Benchmark")
        st.caption(
            "Download all benchmark outputs currently available in this session as one ZIP. "
            "The ZIP is snapshotted and download clicks do not rerun analyses."
        )
        benchmark_zip = get_benchmark_results_zip_snapshot()
        passive_download_button(st, 
            "Download complete Benchmark as ZIP",
            data=benchmark_zip,
            file_name="plant_biosynthetic_atlas_benchmark_complete.zip",
            mime="application/zip",
            use_container_width=True,
            key="download_complete_benchmark_zip",
        )
        with st.expander("What is included in the Benchmark ZIP?", expanded=False):
            st.markdown(
                """
- **legacy/** — available v1-v2d trial tables and settings.
- **v3_level1/** — Level 1 trials, candidates, summary, and settings.
- **v3_level2/** — Level 2/v3.1 trials, candidates, decoy-type summary, summary, settings, and failure diagnostics when available.
- **prospective_holdout/** — post-hoc hidden-compound recovery, ranking metrics, tier summary, and settings when run.
- **README.txt** — benchmark status and exact file manifest.

This ZIP contains **Benchmark results only**. The complete Atlas/network and experimental exports remain in the **Export** tab.
                """
            )


    # ---------------------------------------------------------
    # Complete Atlas export — intentionally rendered late
    # ---------------------------------------------------------
    # Streamlit executes tab contents in script order, regardless of which
    # tab the user clicks. Therefore the global ZIP is constructed only after
    # experimental plausibility and Benchmark code have had a chance to persist
    # their results in st.session_state. It is still rendered inside Export.
    with tabs[4]:

            st.divider()
            st.markdown("#### MassQL queries for prioritized candidates")
            st.caption(
                "One precursor-level MassQL query is generated for each prioritized candidate. "
                "Positive mode combines [M+H]+, [M+Na]+, [M+NH4]+ and [M+K]+ with OR; "
                "negative mode uses [M-H]-. These are MS2 precursor searches and do not assume diagnostic fragments."
            )
            massql_ppm = st.number_input(
                "MassQL precursor tolerance (ppm)",
                min_value=1.0, max_value=100.0, value=10.0, step=1.0,
                key="massql_candidate_tolerance_ppm",
            )
            massql_positive, massql_negative = build_candidate_massql_tables(
                candidate_prioritization=candidate_prioritization,
                nodes=nodes,
                tolerance_ppm=massql_ppm,
            )

            if massql_positive.empty and massql_negative.empty:
                st.info("MassQL tables are unavailable because prioritized candidates with exact masses were not found.")
            else:
                st.markdown("##### Positive mode — common adducts combined with OR")
                st.dataframe(massql_positive, use_container_width=True, hide_index=True)
                passive_download_button(
                    st,
                    "Download positive-mode MassQL table",
                    massql_positive.to_csv(index=False).encode("utf-8"),
                    "plant_atlas_candidate_massql_positive.csv",
                    "text/csv",
                    use_container_width=True,
                    key="download_candidate_massql_positive",
                )

                st.markdown("##### Negative mode — [M-H]-")
                st.dataframe(massql_negative, use_container_width=True, hide_index=True)
                passive_download_button(
                    st,
                    "Download negative-mode MassQL table",
                    massql_negative.to_csv(index=False).encode("utf-8"),
                    "plant_atlas_candidate_massql_negative.csv",
                    "text/csv",
                    use_container_width=True,
                    key="download_candidate_massql_negative",
                )

            st.divider()
            st.markdown("#### Download complete Atlas analysis")
            st.caption(
                "Download one ZIP containing all result files currently available "
                "for this Atlas session. The ZIP is snapshotted and download clicks do not rerun analyses."
            )

            complete_zip = get_complete_results_zip_snapshot(
                graph=graph, nodes=nodes, edges=edges, html=html,
                matched=matched, unmatched=unmatched, resolved=resolved,
            )

            passive_download_button(st, 
                "Download all results as ZIP",
                data=complete_zip,
                file_name="plant_biosynthetic_atlas_complete_results.zip",
                mime="application/zip",
                use_container_width=True,
                key="download_all_results_zip_export_tab",
            )

            with st.expander("What is included in the ZIP?", expanded=False):
                st.markdown(
                    """
    The ZIP contains every result already available in the current session:

    - **network/** — nodes, edges, matched/unmatched study annotations, resolved curated edges, GraphML, interactive HTML, and Cytoscape style.
    - **experimental/** — experimental plausibility table, summary, diagnostics, and cases requiring review, when available.
    - **benchmark/legacy/** — available v1–v2d benchmark results and settings.
    - **benchmark/v3_level1/** — Level 1 hard-structural-decoy results, when available.
    - **benchmark/v3_level2/** — Level 2 adversarial results, v3/v3.1 summaries, settings, and failure diagnostics, when available.
    - **README.txt** — archive manifest.

    Only analyses already run in the current Streamlit session are included.
                    """
                )

    st.warning(
        "An inferred candidate is chemically plausible, not experimentally confirmed. Curated reaction tables are required to establish pathway direction and enzyme-supported biosynthetic relationships."
    )


if __name__ == "__main__":
    main()
