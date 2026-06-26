"""Local mock of the PayPal-style API. Deterministic, offline, no real money.
Generic handler: returns an id named <resource>_id (so create->send binding works)
plus an echo of inputs. Good enough to exercise the full agent end to end."""

import uuid

from fastapi import FastAPI, Request

app = FastAPI(title="Mock PayPal API")


def _resource(path: str) -> str:
    seg = [p for p in path.strip("/").split("/") if not p.startswith("{")]
    noun = seg[0] if seg else "resource"
    return noun[:-1] if noun.endswith("s") else noun


@app.api_route("/{full_path:path}", methods=["GET", "POST", "PUT", "DELETE"])
async def handle(full_path: str, request: Request):
    try:
        body = await request.json()
    except Exception:  # noqa: BLE001
        body = {}
    query = dict(request.query_params)
    resource = _resource(full_path)
    sub = full_path.rstrip("/").split("/")[-1]  # e.g. 'send', 'refund', 'cancel'

    resp: dict = {f"{resource}_id": f"{resource.upper()[:3]}-{uuid.uuid4().hex[:6]}"}
    if request.method == "GET":
        resp = {"items": [], "query": query} if not full_path.count("/") else {
            f"{resource}_id": full_path.split("/")[-1], "status": "ok"}
    if sub in ("send", "cancel", "close", "escalate", "capture", "remind"):
        resp["status"] = sub + "ed" if not sub.endswith("e") else sub + "d"
    if sub == "refund":
        resp = {"refund_id": f"REF-{uuid.uuid4().hex[:6]}", "status": "refunded",
                "amount": body.get("amount")}
    if "sales-volume" in full_path:
        resp = {"sales_volume": 18432.55, "currency": "USD", "period": query}
    if "transaction-summary" in full_path:
        resp = {"count": 142, "gross": 18432.55, "fees": 612.30, "net": 17820.25}

    resp["_echo"] = {**query, **body}
    return resp
