"""Automatic call → contact linking.

The demo audio filenames (`recording-1-<callid>-<recid>.ulaw.wav`) carry NO caller identity,
so linking is best-effort from two additive sources, checked in order on the file's basename:

  1. Filename token: a `-c<phone>` marker before the extension, e.g.
     `recording-1-123-456-c21698123456.ulaw.wav` → phone 21698123456.
     (Convention for future files — real telephony exports can embed caller-ID this way.)
  2. Sidecar CSV `calls_metadata.csv` in the audio pool dir, columns: filename,phone,name
     (filename = exact basename). Lets the supervisor bulk-attach identities without renaming.

Manual linking from the call page (routers/calls.py) always remains available.
"""
import csv
import os
import re

from .config import settings
from . import models

_PHONE_TOKEN = re.compile(r"-c(\+?\d{6,15})(?=\.)")
_METADATA_CSV = "calls_metadata.csv"


def _sidecar_lookup(basename: str) -> tuple[str, str | None] | None:
    path = os.path.join(settings.audio_pool_dir, _METADATA_CSV)
    if not os.path.exists(path):
        return None
    try:
        with open(path, newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                if (row.get("filename") or "").strip() == basename:
                    phone = (row.get("phone") or "").strip()
                    if phone:
                        return phone, (row.get("name") or "").strip() or None
    except Exception:
        pass
    return None


def identity_for_path(audio_path: str) -> tuple[str, str | None] | None:
    """(phone, name|None) for a call's audio file, or None if no identity is derivable."""
    basename = os.path.basename(audio_path or "")
    m = _PHONE_TOKEN.search(basename)
    if m:
        return m.group(1), None
    return _sidecar_lookup(basename)


def get_or_create_contact(db, phone: str, name: str | None = None) -> "models.Contact":
    contact = db.query(models.Contact).filter(models.Contact.phone == phone).first()
    if contact:
        if name and not contact.name:
            contact.name = name
        return contact
    contact = models.Contact(phone=phone, name=name)
    db.add(contact)
    db.flush()
    return contact


def link_call(db, call: "models.Call") -> "models.Contact | None":
    """Auto-link one call to a contact if an identity can be derived. Commits on success."""
    if call.contact_id:
        return call.contact
    ident = identity_for_path(call.audio_path)
    if not ident:
        return None
    contact = get_or_create_contact(db, ident[0], ident[1])
    call.contact_id = contact.id
    db.commit()
    return contact
