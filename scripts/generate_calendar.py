"""Genera el calendario de sesiones del grafo (CSV + .meta.json) desde ``exchange_calendars``.

Fuente explícita y versionada: el ETL solo lee el CSV generado; nunca lleva feriados en el código.

    python scripts/generate_calendar.py --calendar XNYS --start 2026-01-01 --end 2027-12-31 \
        --out data/calendars/XNYS.csv

Columnas del CSV: date, is_trading_day, is_early_close, session_index, non_trading_reason, holiday_name.
``session_index`` es correlativo (1-based) solo en días hábiles; los no hábiles llevan
``non_trading_reason`` = WEEKEND | HOLIDAY y ``session_index`` vacío.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import date, datetime, timedelta, timezone
from importlib.metadata import version
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LIBRARY = "exchange_calendars"
COLUMNS = ["date", "is_trading_day", "is_early_close", "session_index", "non_trading_reason", "holiday_name"]


def build_calendar_rows(calendar: str, start: date, end: date) -> tuple[list[dict], dict]:
    """Una fila por día de calendario entre ``start`` y ``end`` (ambos incluidos) + metadatos."""
    import exchange_calendars as xcals

    if end < start:
        raise ValueError(f"end ({end}) es anterior a start ({start})")
    cal = xcals.get_calendar(calendar, start=start.isoformat(), end=end.isoformat())
    sessions = {ts.date() for ts in cal.sessions}
    early = {ts.date() for ts in cal.early_closes}
    names: dict[date, str] = {}
    if cal.regular_holidays is not None:
        hol = cal.regular_holidays.holidays(pd.Timestamp(start), pd.Timestamp(end), return_name=True)
        names = {ts.date(): str(name) for ts, name in hol.items()}
    adhoc = {pd.Timestamp(ts).date() for ts in cal.adhoc_holidays}

    rows: list[dict] = []
    n_sessions = 0
    day = start
    while day <= end:
        if day in sessions:
            n_sessions += 1
            rows.append({"date": day.isoformat(), "is_trading_day": "true",
                         "is_early_close": "true" if day in early else "false",
                         "session_index": str(n_sessions), "non_trading_reason": "", "holiday_name": ""})
        else:
            weekend = day.weekday() >= 5
            name = "" if weekend else names.get(day, "adhoc" if day in adhoc else "")
            rows.append({"date": day.isoformat(), "is_trading_day": "false", "is_early_close": "false",
                         "session_index": "", "non_trading_reason": "WEEKEND" if weekend else "HOLIDAY",
                         "holiday_name": name})
        day += timedelta(days=1)

    meta = {
        "calendar": calendar,
        "source": f"{LIBRARY}:{calendar}",
        "library": LIBRARY,
        "library_version": version(LIBRARY),
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "start": start.isoformat(),
        "end": end.isoformat(),
        "n_sessions": n_sessions,
    }
    return rows, meta


def write_calendar(rows: list[dict], meta: dict, out: Path) -> tuple[Path, Path]:
    """Escribe ``out`` (CSV) y ``out`` con sufijo ``.meta.json``."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    meta_path = out.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out, meta_path


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Genera el calendario de sesiones del grafo desde exchange_calendars.")
    p.add_argument("--calendar", default="XNYS", help="Código de exchange_calendars (por defecto XNYS)")
    p.add_argument("--start", type=date.fromisoformat, default=date(2026, 1, 1), help="YYYY-MM-DD (incluido)")
    p.add_argument("--end", type=date.fromisoformat, default=date(2027, 12, 31), help="YYYY-MM-DD (incluido)")
    p.add_argument("--out", type=Path, default=None, help="Ruta del CSV (por defecto data/calendars/<calendar>.csv)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    out = args.out or PROJECT_ROOT / "data" / "calendars" / f"{args.calendar}.csv"
    try:
        rows, meta = build_calendar_rows(args.calendar, args.start, args.end)
    except Exception as exc:  # noqa: BLE001 - se informa y se sale con código 1
        print(f"ERROR: no se pudo generar el calendario {args.calendar}: {exc}", file=sys.stderr)
        return 1
    csv_path, meta_path = write_calendar(rows, meta, out)
    print(f"{csv_path} · {len(rows)} días · {meta['n_sessions']} sesiones · {meta['source']} "
          f"{meta['library_version']} · metadatos en {meta_path.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
