"""Rule tier + table parser + cascade plumbing on rendered synthetic PDFs (no HF models)."""
from invoiceiq.extract.cascade import Cascade
from invoiceiq.extract.normalize import values_match
from invoiceiq.extract.rules import RuleExtractor
from invoiceiq.extract.tables import parse_line_items
from invoiceiq.ingest.pdf import load_pdf
from synth.render import render_pdf


def test_table_parser_reads_all_templates(world, tmp_path):
    for t in range(3):
        case = next(c for c in world.cases if c.template == t)
        doc = load_pdf(render_pdf(case, tmp_path / f"{case.case_id}.pdf"))
        lines, conf = parse_line_items(doc, case.header["subtotal"])
        assert len(lines) == len(case.lines)
        assert conf == 1.0
        for got, want in zip(lines, case.lines):
            assert abs(got.amount - want["amount"]) < 0.01 and got.qty == want["qty"]


def test_rule_extractor_core_fields(world, tmp_path):
    hits = total = 0
    for case in world.cases[:30]:
        doc = load_pdf(render_pdf(case, tmp_path / f"{case.case_id}.pdf"))
        out = RuleExtractor().extract(doc)
        for f in ("invoice_number", "total", "iban", "subtotal"):
            total += 1
            hits += values_match(f, out.get(f, (None,))[0], case.header.get(f))
    assert hits / total > 0.9


def test_cascade_without_layout_model_flags_and_falls_back(world, tmp_path):
    case = world.cases[0]
    doc = load_pdf(render_pdf(case, tmp_path / "c.pdf"))
    ex = Cascade().extract(doc)  # layout backend disabled in tests -> everything goes to fallback tier
    assert ex.extraction_path and ex.extraction_path[0].startswith("fallback")
    assert values_match("total", ex.get("total"), case.header["total"])
    assert all(fv.source in {"fallback", "layout"} for fv in ex.fields.values())
