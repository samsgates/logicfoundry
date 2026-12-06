"""CPU document conversion and auditable rule candidates."""

import io, os, re, shutil, subprocess, tempfile, zipfile
from pathlib import Path
import fitz
from docx import Document
from .engine import Invalid


def block(i, text, loc):
    return {
        "id": str(i),
        "text": text.strip(),
        "locator": loc,
        "disposition": "unreviewed",
    }


def extract(name, data, mapping=None):
    ext = Path(name).suffix.lower()
    from .datasets import extract_dataset, is_dataset, max_upload_bytes

    limit = max_upload_bytes(name)
    if len(data) > limit:
        raise Invalid(f"{limit // 1024**2} MiB limit exceeded")
    if is_dataset(name):
        return extract_dataset(name, data, mapping)
    out = []
    if ext in (".txt", ".md"):
        if b"\0" in data:
            raise Invalid("Text contains binary content")
        s = data.decode("utf-8-sig")
        pos = 0
        for n, line in enumerate(s.splitlines(keepends=True), 1):
            if line.strip():
                out.append(
                    block(
                        n,
                        line,
                        {
                            "line": n,
                            "start": pos,
                            "end": pos + len(line.rstrip(chr(10) + chr(13))),
                        },
                    )
                )
            pos += len(line)
        if ext == ".md":
            import yaml

            lines = s.splitlines()
            start = 0
            front = {}
            if lines and lines[0] == "---":
                try:
                    end = lines.index("---", 1)
                except ValueError:
                    raise Invalid("Unterminated Markdown frontmatter")
                if end > 200:
                    raise Invalid("Frontmatter exceeds limit")
                front = yaml.safe_load("\n".join(lines[1:end])) or {}
                if (
                    not isinstance(front, dict)
                    or "type" in front
                    and not isinstance(front["type"], str)
                ):
                    raise Invalid("Invalid OKF frontmatter")
                start = end + 1
            heading = []
            fenced = False
            for b in out:
                text = b["text"]
                if b["locator"]["line"] <= start:
                    b["disposition"] = "reference"
                    b["kind"] = "metadata"
                    continue
                if text.startswith(chr(96) * 3):
                    fenced = not fenced
                    b["kind"] = "example"
                elif fenced:
                    b["kind"] = "example"
                elif text.startswith("#"):
                    level = len(text) - len(text.lstrip("#"))
                    heading = heading[: level - 1] + [text[level:].strip()]
                    b["kind"] = "heading"
                b["locator"]["section"] = heading[:]
                if front.get("type"):
                    b["concept_type"] = front["type"]
                if isinstance(front.get("title"), str) and front["title"].strip():
                    b["doc_title"] = front["title"].strip()
                if heading:
                    b["title"] = heading[-1]
                elif isinstance(front.get("title"), str) and front["title"].strip():
                    b["title"] = front["title"].strip()
                if isinstance(front.get("tags"), list):
                    b["tags"] = [str(t).strip().lower() for t in front["tags"] if str(t).strip()]
                links = re.findall(r"\[[^]]+\]\(([^)]+)\)", text)
                if links:
                    b["links"] = links
    elif ext == ".pdf":
        if not data.startswith(b"%PDF"):
            raise Invalid("Expected PDF signature")
        with fitz.open(stream=data, filetype="pdf") as doc:
            if doc.needs_pass or len(doc) > 500:
                raise Invalid("Encrypted or oversized PDF")
            for n, page in enumerate(doc, 1):
                if page.rect.width * page.rect.height > 4000000:
                    raise Invalid("Page area exceeds conversion limit")
                blocks = page.get_text("blocks", sort=True)
                if not any(str(v[4]).strip() for v in blocks):
                    pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
                    p = subprocess.run(
                        ["tesseract", "stdin", "stdout", "--psm", "6"],
                        input=pix.tobytes("png"),
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        timeout=45,
                        check=True,
                    )
                    blocks = [(*tuple(page.rect), p.stdout.decode(), 0, 0)]
                    method = "ocr"
                else:
                    method = "text"
                for j, v in enumerate(blocks):
                    if str(v[4]).strip():
                        out.append(
                            block(
                                f"{n}.{j}",
                                v[4],
                                {
                                    "page": n,
                                    "bbox": list(v[:4]),
                                    "origin": "top-left",
                                    "unit": "pt",
                                    "rotation": page.rotation,
                                    "dimensions": [page.rect.width, page.rect.height],
                                    "method": method,
                                },
                            )
                        )
    elif ext == ".docx":
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            if (
                len(z.infolist()) > 5000
                or sum(v.file_size for v in z.infolist()) > 100 * 1024**2
            ):
                raise Invalid("Expanded document exceeds limit")
            if "word/document.xml" not in z.namelist():
                raise Invalid("Invalid Word document")
            xml = z.read("word/document.xml")
            if b"<w:ins " in xml or b"<w:del " in xml:
                raise Invalid("Resolve tracked changes before ingestion")
        doc = Document(io.BytesIO(data))
        for n, p in enumerate(doc.paragraphs):
            if p.text.strip():
                out.append(block(f"p{n}", p.text, {"paragraph": n}))
        for n, table in enumerate(doc.tables):
            headers = [c.text for c in table.rows[0].cells]
            for j, row in enumerate(table.rows):
                for k, c in enumerate(row.cells):
                    if c.text.strip():
                        out.append(
                            block(
                                f"t{n}.{j}.{k}",
                                c.text,
                                {
                                    "table": n,
                                    "row": j,
                                    "column": k,
                                    "header": headers[k] if k < len(headers) else "",
                                },
                            )
                        )
    elif ext == ".doc":
        if not data.startswith(bytes.fromhex("D0CF11E0A1B11AE1")):
            raise Invalid("Expected legacy binary Word signature")
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "source.doc").write_bytes(data)
            subprocess.run(
                [
                    shutil.which("soffice") or "libreoffice",
                    "-env:UserInstallation=" + (p / "profile").as_uri(),
                    "--headless",
                    "--convert-to",
                    "docx",
                    "--outdir",
                    tmp,
                    str(p / "source.doc"),
                ],
                check=True,
                timeout=100,
                capture_output=True,
            )
            out = extract("source.docx", (p / "source.docx").read_bytes())
            for v in out:
                v["locator"]["via"] = "LibreOffice DOCX"
    else:
        raise Invalid("Supported formats: PDF, DOC, DOCX, MD, TXT")
    if not out:
        raise Invalid("Document contains no readable blocks")
    return out


def ref(k):
    return {"op": "ref", "path": "case." + k}


def lit(x):
    return {
        "op": "literal",
        "type": "boolean"
        if type(x) is bool
        else "integer"
        if type(x) is int
        else "string",
        "value": x,
    }


def op(name, *args):
    return {"op": name, "args": list(args)}


def slug(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")[:62]


def candidates(blocks):
    """Recognizers propose typed, source-linked drafts. Unknown prose stays visible."""
    rules = []
    goals = {}
    fields = {}
    issues = []
    for b in blocks:
        if b.get("kind") in ("metadata", "example", "heading"):
            continue
        s = " ".join(b["text"].strip("# *").split())
        if re.search(
            r"except as (?:described|provided) in|see missing appendix", s, re.I
        ):
            issues.append({"block": b["id"], "message": "Resolve external dependency"})
        m = re.fullmatch(r"(.{2,65}?) (?:means|is defined as) (.+?)[.]?", s, re.I)
        if m:
            label, meaning = m.groups()
            g = "define_" + slug(label)
            goals[g] = {
                "kind": "reference",
                "utterances": ["what is " + label, "define " + label],
                "answer": {"definition": meaning.rstrip(".")},
                "evidence": [b["id"]],
            }
            continue
        m = re.fullmatch(
            r"(?:For (\w+), )?[Ii]f ([A-Za-z_ ]+) (is at most|is at least|is below|is above|equals|is) (.+?), (?:route to |return )(.+?)\.",
            s,
        )
        if m:
            grp, field, cmp, value, out = m.groups()
            g = grp or "classify"
            f = slug(field)
            val = (
                int(value)
                if re.fullmatch(r"-?\d+", value)
                else {"true": True, "false": False}.get(value.lower(), value)
            )
            fields[f] = {"type": lit(val)["type"]}
            goals.setdefault(
                g,
                {
                    "kind": "decision",
                    "utterances": [g.replace("_", " ")],
                    "hit_policy": "unique",
                },
            )
            cond = op(
                {
                    "is at most": "lte",
                    "is at least": "gte",
                    "is below": "lt",
                    "is above": "gt",
                    "equals": "eq",
                    "is": "eq",
                }[cmp],
                ref(f),
                lit(val),
            )
            rules.append(
                {
                    "rule_id": "rule_" + slug(b["id"]),
                    "goal": g,
                    "when": cond,
                    "then": {"result": out},
                    "evidence_ids": [b["id"]],
                }
            )
            continue
        m = re.fullmatch(r"(.+?) requires (.+?)\.", s, re.I)
        if m:
            name, items = m.groups()
            g = "checklist_" + slug(name)
            goals[g] = {
                "kind": "reference",
                "utterances": ["what is required for " + name],
                "answer": {
                    "required": [x.strip() for x in re.split(r",| and ", items)]
                },
                "evidence": [b["id"]],
            }
    return {"goals": goals, "fields": fields, "rules": rules, "issues": issues}
