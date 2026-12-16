"""
Evaluator: turn each finished session's real Alpaca fills into an entry in results.json.

The scoring itself is in evaluator_v2.py. This file finds the sessions to record, carries the balance forward and
corrects missed exits. The v1 sessions (until 20 Nov 2026) are all recorded; the code that scored them is in git history.

The session date always comes from the plan file, never from the clock, so a
run that GitHub starts hours late still records the right day.
"""
import datetime as dt
import os

from alpaca.trading.enums import OrderSide, QueryOrderStatus
from alpaca.trading.requests import GetOrdersRequest

import broker
import evaluator_v2
from market_session import now_ny
from storage import (CANDIDATES_DIR, CONFIRMATION_FILE, PREREG_FILE, RESULTS_FILE, PLANS_DIR, SCORE_BAND_FILE, SCORES_DIR,
                     all_plan_paths, exit_order_id, late_exit_order_id, load_json, plan_path, save_json)

INITIAL_CAPITAL = broker.FUND_SIZE_USD  # starting value of the fund shown on the site

# Wait this long after the close before expecting closing fills and complete 1-minute bars.
SETTLE_AFTER_CLOSE = dt.timedelta(minutes=10)


def _late_exit_price(ticker: str, session_date: str, session_close: dt.datetime, client, side: str = "long"):
    """
    Real price of the sell that closed a missed exit later (normally the next morning's
    safety net), or None while it has not filled. Tagged sells are found by id; sells from
    before tagging existed are found as the first filled SELL of that stock after the close.
    """
    tagged = broker.existing_order(late_exit_order_id(session_date, ticker), client)
    if tagged is not None:
        if broker.status_of(tagged) == "filled":
            return float(tagged.filled_avg_price)
        if broker.status_of(tagged) not in broker.FINAL_STATUSES:
            return None  # still queued: wait for its fill
        # cancelled/expired: the position was closed some other way, so look for that fill below
    orders = client.get_orders(GetOrdersRequest(
        status=QueryOrderStatus.CLOSED, symbols=[ticker], side=OrderSide.BUY if side == "short" else OrderSide.SELL,
        after=session_close, until=session_close + dt.timedelta(days=5), direction="asc", limit=20))
    for o in sorted(orders, key=lambda o: o.submitted_at):
        if broker.status_of(o) == "filled" and o.client_order_id != exit_order_id(session_date, ticker):
            return float(o.filled_avg_price)
    return None


def revise_missed_exits(results: list, plans_dir=PLANS_DIR, client=None) -> bool:
    """
    Replace "missed" exits (valued at the official close) with the real price the shares were
    later sold at, mark them "late", and shift every later session's balances by the same
    dollar difference so the running fund value stays consistent. Returns True if anything changed.
    """
    client = client or broker.trading_client
    changed = False
    for i, entry in enumerate(results):
        missed = [t for t in entry.get("trades", []) if t.get("exit_status") == "missed"]
        plan = load_json(plan_path(entry["date"], plans_dir), default=None) if missed else None
        if not plan:
            continue
        close = dt.datetime.fromisoformat(plan["market_close"])
        delta = delta_net = 0.0
        for t in missed:
            sign = -1 if t.get("side") == "short" else 1
            price = _late_exit_price(t["ticker"], entry["date"], close, client, t.get("side", "long"))
            if price is None:
                continue
            d = sign * t["qty"] * (price - t["exit_price"])
            d_net = d - 0.0005 * t["qty"] * (price - t["exit_price"])   # the exit's 5 bps cost moves with its price
            print(f"Revising {entry['date']} {t['ticker']}: exit ${t['exit_price']:,.2f} (close estimate) "
                  f"-> ${price:,.2f} (real late sell), {d:+,.2f} USD")
            t["exit_price"] = round(price, 2)
            t["exit_status"] = "late"
            t["performance_pct"]["EOD"] = round(sign * (price - t["open_price"]) / t["open_price"] * 100, 2)
            if "pnl_usd" in t:
                t["pnl_usd"]["EOD"] = round(t["pnl_usd"]["EOD"] + d, 2)
            if "pnl_usd_net" in t:  # v2 trade: keep the net figures and the side totals consistent
                # keep the at-the-close return the strategy is judged on (entries from before the field existed)
                t.setdefault("performance_pct_net_close", t["performance_pct_net"]["EOD"])
                t["pnl_usd_net"]["EOD"] = round(t["pnl_usd_net"]["EOD"] + d_net, 2)
                t["performance_pct_net"]["EOD"] = round(t["pnl_usd_net"]["EOD"] / t["allocation_usd"] * 100, 2)
                side = entry.get("by_side", {}).get(t.get("side", "long"))
                if side:
                    side["pnl_usd"]["EOD"] = round(side["pnl_usd"]["EOD"] + d, 2)
                    side["pnl_usd_net"]["EOD"] = round(side["pnl_usd_net"]["EOD"] + d_net, 2)
                    if side["invested_usd"]:
                        side["return_pct"]["EOD"] = round(side["pnl_usd"]["EOD"] / side["invested_usd"] * 100, 2)
            delta += d
            delta_net += d_net
        if delta:
            entry["portfolio_curve"]["EOD"] = round(entry["portfolio_curve"]["EOD"] + delta, 2)
            entry["ending_balance"] = entry["portfolio_curve"]["EOD"]
            if "portfolio_curve_net" in entry:
                entry["portfolio_curve_net"]["EOD"] = round(entry["portfolio_curve_net"]["EOD"] + delta_net, 2)
                entry["ending_balance_net"] = entry["portfolio_curve_net"]["EOD"]
            for later in results[i + 1:]:
                later["starting_balance"] = round(later["starting_balance"] + delta, 2)
                later["ending_balance"] = round(later["ending_balance"] + delta, 2)
                later["portfolio_curve"] = {k: round(v + delta, 2) for k, v in later["portfolio_curve"].items()}
                if "portfolio_curve_net" in later:
                    later["portfolio_curve_net"] = {k: round(v + delta, 2) for k, v in later["portfolio_curve_net"].items()}
                    later["ending_balance_net"] = later["portfolio_curve_net"]["EOD"]
            changed = True
    return changed


def save_results(results_file, results) -> None:
    """
    Write results.json and, next to it, summary.json: the same sessions with only what the portfolio's
    home page draws. results.json grows by ~17 KB a session, too much to download for one chart.
    """
    save_json(results_file, results)
    keys = ("date", "starting_balance", "ending_balance", "ending_balance_net", "strategy")
    save_json(os.path.join(os.path.dirname(results_file), "summary.json"), [
        {**{k: r[k] for k in keys if k in r},
         "trades": [{"ticker": t.get("ticker"), "side": t.get("side", "long"),
                     "pnl_usd": {"EOD": (t.get("pnl_usd") or {}).get("EOD")}} for t in r.get("trades", [])]}
        for r in results
    ])


def _log_missing_candidates(results, plans_dir, bars_fn, scores_dir, candidates_dir) -> bool:
    """Write the would-have-traded log of every recorded v2 session that has none, so a failed price download is
    retried on the next run. Returns True if any was written."""
    logged = False
    for entry in results:
        date = entry["date"]
        if entry.get("strategy") != "v2" or os.path.exists(os.path.join(candidates_dir, f"{date}.csv")):
            continue
        try:
            plan = load_json(plan_path(date, plans_dir), default=None)
            if plan and evaluator_v2.log_candidates(plan, entry, bars_fn, scores_dir, candidates_dir):
                logged = True
        except Exception as e:
            print(f"::warning::Could not write the would-have-traded log for {date} (the next run will retry): {e}")
    return logged


def evaluate_pending(now=None, plans_dir=PLANS_DIR, results_file=RESULTS_FILE, client=None, bars_fn=None,
                     scores_dir=SCORES_DIR, candidates_dir=CANDIDATES_DIR, confirmation_file=CONFIRMATION_FILE,
                     prereg_file=PREREG_FILE, score_band_file=SCORE_BAND_FILE) -> int:
    """
    Evaluate every finished session that is not in results.json yet, oldest first.
    Stops at the first session that is not ready, so balances always carry
    forward in date order. Returns the number of sessions written.
    """
    now = now or now_ny()
    client = client or broker.trading_client
    results = load_json(results_file, default=[])
    if not isinstance(results, list):
        raise RuntimeError("results.json is not a list; refusing to overwrite it")
    done = {r.get("date") for r in results if isinstance(r, dict)}

    # First correct earlier sessions whose exit was missed and has since been sold for real,
    # so new sessions carry forward the corrected balance.
    if revise_missed_exits(results, plans_dir, client):
        save_results(results_file, results)
    if _log_missing_candidates(results, plans_dir, bars_fn, scores_dir, candidates_dir):
        evaluator_v2.update_confirmation(results, candidates_dir, confirmation_file, prereg_file)

    written = 0
    for path in all_plan_paths(plans_dir):
        plan = load_json(path, default=None)
        if not plan or plan.get("session_date") in done:
            continue
        session_close = dt.datetime.fromisoformat(plan["market_close"])
        print(f"--- EVALUATING SESSION {plan['session_date']} (now {now:%Y-%m-%d %H:%M %Z}) ---")
        if now < session_close + SETTLE_AFTER_CLOSE:
            print(f"Session has not finished settling (closes {session_close:%H:%M %Z}). Try later.")
            break

        if plan.get("strategy") != "v2":
            raise RuntimeError(f"{plan['session_date']} is a v1 plan missing from results.json: restore results.json from git")
        # One continuous fund: v2 continues v1's balance (the paper account was not reset at the switch-over);
        # entries with "strategy": "v2" mark where the strategy changed.
        starting_balance = float(results[-1]["ending_balance"]) if results else INITIAL_CAPITAL
        try:
            entry = evaluator_v2.evaluate_plan_v2(plan, starting_balance, client, bars_fn, now=now)
        except evaluator_v2.NotReady as e:
            print(f"Not ready yet: {e}. Try later.")
            break
        results.append(entry)
        save_results(results_file, results)
        _log_missing_candidates(results, plans_dir, bars_fn, scores_dir, candidates_dir)
        conf = evaluator_v2.update_confirmation(results, candidates_dir, confirmation_file, prereg_file)
        print(f"Confirmation: {conf['sessions']} sessions, {conf['trades']} trades, IC {conf['ic']} (t {conf['ic_t']})")
        if dt.date.fromisoformat(plan["session_date"]).weekday() == 4 and os.path.exists(score_band_file):
            import alerts  # weekly drift check, on Fridays
            note = alerts.score_drift_notice(candidates_dir, load_json(score_band_file, default=None))
            if note:
                print(f"::notice::{note}")
        written += 1
        print(f"\nRecorded {plan['session_date']}: ending balance ${entry['ending_balance']:,.2f}")

    if written == 0:
        print("No new sessions to record.")
    return written


if __name__ == "__main__":
    evaluate_pending()
