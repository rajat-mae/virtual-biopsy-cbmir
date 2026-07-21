from __future__ import annotations
from typing import Any, Dict, List

def render_template_answer(evidence: Dict[str, Any]) -> str:
    q = evidence.get("question", "").strip()
    qp = evidence.get("query_patient", {})
    pid = qp.get("pid", "UNKNOWN")

    lines: List[str] = []
    lines.append(f"Virtual-biopsy retrieval summary for {pid}")
    if q:
        lines.append(f"Question: {q}")
    lines.append("")

    lines.append("1) PET hotspot candidates (tile centers in Z,Y,X):")
    hs = qp.get("top_pet_hotspots", []) or []
    if not hs:
        lines.append("   - No PET hotspots available (missing heatmap/tiles).")
    else:
        for h in hs[:5]:
            lines.append(f"   - {h.get('center_zyx')} (heat={float(h.get('heat',0.0)):.3f})")

    lines.append("")
    lines.append("2) Retrieved similar hotspot-pattern cases:")
    rcases = evidence.get("retrieved_cases", []) or []
    if not rcases:
        lines.append("   - No retrieved cases (index empty or retrieval failed).")
    else:
        for c in rcases[:5]:
            lab = c.get("known_labels", {})
            lines.append(f"   - {c.get('pid')} (sim={float(c.get('similarity',0.0)):.3f}) labels={lab}")

    lines.append("")
    lines.append("3) Biology signals (RNA pathway evidence, if available):")
    rna = qp.get("top_rna_signals", []) or []
    if not rna:
        lines.append("   - RNA evidence not available or not provided.")
    else:
        for r in rna[:6]:
            lines.append(f"   - {r.get('pathway')}: score={float(r.get('score',0.0)):.3f}")

    lines.append("")
    lines.append("4) Retrieved-case patterns (descriptive, not diagnostic):")
    if rcases:
        subtype_counts = {}
        cancer_counts = {0: 0, 1: 0}
        for c in rcases:
            kl = c.get("known_labels", {}) or {}
            if kl.get("cancer", None) is not None:
                cancer_counts[int(kl["cancer"])] = cancer_counts.get(int(kl["cancer"]), 0) + 1
            st = kl.get("subtype", None)
            if st is not None:
                subtype_counts[str(st)] = subtype_counts.get(str(st), 0) + 1
        lines.append(f"   - Cancer labels in top-{min(5,len(rcases))}: {cancer_counts}")
        lines.append(f"   - Subtype distribution: {subtype_counts if subtype_counts else 'not available'}")
    else:
        lines.append("   - Not available.")

    lines.append("")
    lines.append("Clinical note: Similarity search is decision support; confirm hotspot regions with radiology review, ROI constraints, and pathology where available.")
    return "\n".join(lines)


# Backward-compatible alias

def template_response(evidence) -> str:
    return render_template_answer(evidence)
