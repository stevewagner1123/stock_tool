"""Stock Decision Tracker — Phase 2 UI.   Run with:  streamlit run app.py

HOW STREAMLIT ACTUALLY WORKS (the one concept everything hinges on)
-------------------------------------------------------------------
Streamlit is not event-driven like a normal GUI. Every interaction —
every button press, every keystroke in some widgets — RERUNS THIS ENTIRE
SCRIPT top to bottom, and the page you see is just whatever the latest
run drew. Consequences:

  * There is no "click handler updates the page" — a click causes a
    rerun, and your code notices the click because st.button() returns
    True during that one rerun.
  * Anything that must survive between reruns goes in st.session_state
    (a dict that persists per browser tab).
  * st.form batches its widgets: nothing reruns until Submit — which is
    why the entry form doesn't hammer the database on every keystroke.
  * Expensive work must be cached (@st.cache_data) or it re-executes on
    every interaction anywhere on the page.

This model is why the engines live in stocktool/ — code in this file
runs dozens of times per session, so it should only ever be cheap glue.

Rule of the repo: no business logic below this line, only widgets.
"""

from __future__ import annotations
import pandas as pd
import streamlit as st

from stocktool.db import init_db
from stocktool import links, entry, marketdata
from stocktool import returns as R
from stocktool import counterfactual as CF
from stocktool import ols as OLS
from stocktool import hypotheses as HYP
from stocktool import factors as FF
from stocktool import screener as SCR
from stocktool import options_math as OM
from stocktool import optionsdata as OD
from stocktool import options_journal as OJ

st.set_page_config(page_title="Stock Decision Tracker", page_icon="📒",
                   layout="wide")


def learn(title: str, body: str):
    """The 'how this works' panel — one component so every metric's
    formula/intuition/failure-mode explainer looks and behaves the same
    (a Phase 7 consolidation; earlier screens use the same expander
    pattern inline)."""
    with st.expander(f"{title} (how this works)"):
        st.markdown(body)


def get_con():
    """A fresh connection per rerun. SQLite connections are cheap to open,
    and short-lived connections sidestep every cross-thread/locking issue
    Streamlit's rerun model could otherwise cause. (This is the same
    'one connection per call-site' choice db.py made in Phase 1.)"""
    return init_db()


con = get_con()

st.sidebar.title("📒 Decision Tracker")
page = st.sidebar.radio(
    "Screen",
    ["Review queue", "New decision", "Portfolio", "Performance", "Scorecards", "Regression", "Screener", "Options"],
    label_visibility="collapsed",
)
qs = links.queue_stats(con)
if (qs["inferred"] + qs["unknown"]) > 0:
    st.sidebar.warning(
        f"{qs['inferred'] + qs['unknown']} proceeds links await review "
        f"({qs['inferred']} inferred, {qs['unknown']} unknown)."
    )
else:
    st.sidebar.success("Proceeds links: all confirmed ✓")


# ===========================================================================
# SCREEN 1 — Review queue (first because data quality gates every metric)
# ===========================================================================
if page == "Review queue":
    st.header("Proceeds-link review")
    with st.expander("Why am I doing this? (how this works)"):
        st.markdown(
            """A sell is graded against **what the money did next**, so every
sell needs a confirmed destination: another **decision**, **cash**, or
**external** (money left the account — those sells are graded on timing
only, never on the choice to sell).

The migration could only *infer* same-day rotations and defaulted the rest
to cash. Until you confirm or correct each link, the rotation scorecard
would be statistics built on guesses — so it stays locked behind this
queue. Confirming a link marks it `CONFIRMED`; that's the evidence
standard everything downstream trusts."""
        )

    queue = links.pending_links(con)
    if not queue:
        st.success("Queue empty — every sell's proceeds are accounted for. "
                   "The rotation scorecard (Phase 3) now has honest inputs.")
    st.caption(f"{len(queue)} remaining")

    for row in queue:
        guess = (f"→ {row['dest_ticker']} (same-day buy, inferred)"
                 if row["destination_kind"] == "DECISION"
                 else f"→ {row['destination_kind']} (unverified default)")
        title = (f"{row['decided_on']} · sold {row['ticker']} · "
                 f"{row['qty']:g} sh @ {row['price']:.2f} "
                 f"(~${row['proceeds']:,.0f})  {guess}")
        with st.expander(title):
            if row["thesis_raw"] or row["note"]:
                st.caption(f"Recorded reason: {row['thesis_raw'] or row['note']}")

            cands = links.candidate_destinations(con, row["sell_id"])
            labels = {
                c["id"]: (f"{c['ticker']} — bought {c['decided_on']} "
                          f"({c['qty']:g} sh @ {c['price']:.2f}, "
                          f"~${c['cost']:,.0f})")
                for c in cands
            }

            with st.form(f"link_{row['link_id']}"):
                kind = st.radio(
                    "Where did this money go?",
                    ["Another decision", "Stayed in cash", "Left the account"],
                    horizontal=True,
                )
                dest = None
                if labels:
                    dest = st.selectbox(
                        "Buy it funded (±7 days shown)",
                        options=list(labels),
                        format_func=labels.get,
                        index=(list(labels).index(row["dest_decision_id"])
                               if row["dest_decision_id"] in labels else 0),
                    )
                elif kind == "Another decision":
                    st.info("No buys within ±7 days. If the money funded a "
                            "later buy, log/locate that decision first.")
                amount = st.number_input(
                    "Dollars routed (0 = all of it)", min_value=0.0, value=0.0,
                    help="Use this when one sell funded several things; "
                         "add the remainder as a second link afterward.",
                )
                if st.form_submit_button("Confirm"):
                    kmap = {"Another decision": "DECISION",
                            "Stayed in cash": "CASH",
                            "Left the account": "EXTERNAL"}
                    try:
                        links.resolve_link(
                            con, row["link_id"], kmap[kind],
                            dest_decision_id=dest if kmap[kind] == "DECISION" else None,
                            amount=amount or None,
                        )
                        st.rerun()  # redraw with this item gone
                    except ValueError as e:
                        st.error(str(e))


# ===========================================================================
# SCREEN 2 — New decision (snapshot capture starts today)
# ===========================================================================
elif page == "New decision":
    st.header("Log a decision")
    with st.expander("Why so many fields? (how this works)"):
        st.markdown(
            """The extra fields are **regression features captured at the only
moment they exist** — now. Conviction, thesis, and horizon are what you
believe; VIX/SPY/momentum are what the market is doing (captured
automatically on save). Phase 4 regresses outcomes on exactly these.

**Hypothetical trades are first-class**: uncheck *real money* and log
paper trades freely — free training data, free practice, excluded from
real P&L. **Forced sells** (needed the cash) get graded on timing only."""
        )

    vocab = entry.thesis_vocab(con)
    with st.form("new_decision", clear_on_submit=True):
        c1, c2, c3, c4 = st.columns(4)
        ticker = c1.text_input("Ticker")
        action = c2.selectbox("Action", ["BUY", "SELL"])
        qty = c3.number_input("Shares", min_value=0.0, step=1.0)
        price = c4.number_input("Fill price", min_value=0.0, format="%.2f")

        c5, c6, c7 = st.columns(3)
        conviction = c5.slider("Conviction", 1, 5, 3,
                               help="Gut level at decision time. Phase 4 tests "
                                    "whether this number carries any signal.")
        thesis = c6.selectbox("Thesis", ["(new…)"] + vocab)
        if thesis == "(new…)":
            thesis = c6.text_input("New thesis tag",
                                   help="Keep tags coarse — with ~30 closed "
                                        "lots, ten categories is already thin.")
        horizon = c7.selectbox("Horizon", ["MONTHS", "DAYS", "YEARS"])

        note = st.text_area("Why? (free text, for future-you)")
        c8, c9 = st.columns(2)
        is_real = c8.checkbox("Real money", value=True)
        is_disc = c9.checkbox("Discretionary (uncheck if forced/needed cash)",
                              value=True)

        if st.form_submit_button("Record decision", type="primary"):
            try:
                with st.spinner("Recording + capturing market snapshot…"):
                    did = entry.record_decision(
                        con, ticker=ticker, action=action, qty=qty,
                        price=price, conviction=conviction,
                        thesis=thesis or None, horizon=horizon,
                        note=note or None, is_real=is_real,
                        is_discretionary=is_disc,
                    )
                snap = con.execute(
                    "SELECT * FROM snapshots WHERE decision_id=?", (did,)
                ).fetchone()
                st.success(f"Recorded decision #{did}. "
                           + ("It's in the proceeds review queue."
                              if action == "SELL" and is_real else ""))
                if snap and snap["vix_close"] is not None:
                    st.info(f"Snapshot: SPY {snap['spy_close']:.2f} · "
                            f"VIX {snap['vix_close']:.2f} · "
                            f"30d mom {(snap['mom_30d'] or 0)*100:+.1f}% · "
                            f"{(snap['pct_off_52w_high'] or 0)*100:.1f}% off 52w high")
                else:
                    st.warning("Snapshot fetch failed (offline?). The decision "
                               "is saved; snapshot has NULLs and can be repaired.")
            except ValueError as e:
                st.error(str(e))


# ===========================================================================
# SCREEN 3 — Portfolio (honest v1: positions + realized curve)
# ===========================================================================
elif page == "Portfolio":
    st.header("Portfolio")
    if st.button("↻ Refresh prices (yfinance)"):
        with st.spinner("Fetching daily history…"):
            # Full window: a partial one leaves older adj_close rows stale.
            rep = marketdata.refresh_prices(
                con, marketdata.open_tickers(con),
                lookback_days=marketdata.full_history_lookback(con))
        st.toast(f"Updated {len(rep['ok'])} tickers ({rep['rows']} rows)."
                 + (f" Failed: {', '.join(rep['failed'])}" if rep["failed"] else ""))

    with st.expander("What this page can honestly show (how this works)"):
        st.markdown(
            """Unrealized P&L uses your **fill price vs the raw close** (you
were filled at tape prices). The realized curve below is **cumulative
realized P&L on known-basis closures only** — orphan lots with unknown
basis are *excluded, not guessed* (design rule #3).

A proper **equity curve vs SPY** needs time-weighted returns to handle
deposits/withdrawals — that math is the start of Phase 3, and doing it
naively here would quietly lie to you. Better an honest small chart than
a confident wrong one."""
        )

    st.subheader("Open positions")
    pos = con.execute(
        """SELECT ticker, SUM(remaining_qty) AS shares,
                  SUM(remaining_qty*cost_basis)/SUM(remaining_qty) AS avg_basis
           FROM lots WHERE remaining_qty > 1e-9 AND is_baseline=0
           GROUP BY ticker ORDER BY ticker"""
    ).fetchall()
    if pos:
        rows = []
        for p in pos:
            px = marketdata.latest_cached(con, p["ticker"])
            last = px["close"] if px else None
            rows.append({
                "Ticker": p["ticker"],
                "Shares": round(p["shares"], 3),
                "Avg basis": round(p["avg_basis"], 2),
                "Last close": round(last, 2) if last else None,
                "As of": px["on_date"] if px else "no cache — hit Refresh",
                "Unrealized $": round((last - p["avg_basis"]) * p["shares"], 2)
                                if last else None,
                "Unrealized %": round((last / p["avg_basis"] - 1) * 100, 1)
                                if last else None,
            })
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    else:
        st.info("No open positions in the ledger.")

    st.subheader("Cumulative realized P&L (known basis)")
    closed = con.execute(
        """SELECT d.decided_on AS sold_on,
                  (c.sell_price - l.cost_basis) * c.qty AS pnl
           FROM closures c
           JOIN lots l ON l.id = c.lot_id
           JOIN decisions d ON d.id = c.sell_decision_id
           WHERE l.cost_basis IS NOT NULL AND d.is_real=1
           ORDER BY d.decided_on"""
    ).fetchall()
    if closed:
        df = pd.DataFrame([dict(r) for r in closed])
        df["sold_on"] = pd.to_datetime(df["sold_on"])
        df = df.groupby("sold_on")["pnl"].sum().cumsum().rename("Realized $")
        st.line_chart(df)
    else:
        st.info("No known-basis closures yet.")


# ===========================================================================
# SCREEN 4 — Performance (the equity curve Phase 2 refused to fake)
# ===========================================================================
elif page == "Performance":
    st.header("Performance — growth of $1 vs SPY")
    with st.expander("Why growth-of-$1 and not account value? (how this works)"):
        st.markdown(
            """Your account balance mixes two things: **how well you picked**
and **when you happened to add or remove money**. The time-weighted
return (TWR) strips out the flows — each day's return is measured only on
capital that was at risk — so the curve below is the pure picking skill,
and comparing it to SPY is finally fair.

Two honesty notes baked into the math: flows here are *trades at
execution prices*, so they're stripped with the end-of-day convention
(the start-of-day convention would silently delete rotation-day gains —
a bug this codebase caught in its own tests); and unknown-basis baseline
lots are excluded entirely rather than guessed."""
        )

    ps = CF.portfolio_series(con)
    if not ps["dates"]:
        st.info("No non-baseline lots to curve yet.")
    elif ps["excluded"]:
        st.warning(f"No cached prices for: {', '.join(ps['excluded'])}. "
                   "Hit ↻ below, then reload — the curve would be wrong "
                   "without them, so it stays hidden.")
    else:
        daily = R.twr_daily(ps["values"], ps["flows"], flows_at="end")
        spy_d = CF.spy_daily_returns(con, ps["dates"])
        me = R.growth_curve(daily)
        spy = R.growth_curve(spy_d)
        df = pd.DataFrame({"Me (TWR)": me, "SPY": spy},
                          index=pd.to_datetime(ps["dates"]))
        st.line_chart(df)

        twr = R.compound(daily)
        days = len(ps["dates"])
        ann = R.annualize(twr, days)
        dd = R.max_drawdown(me)
        sh = R.sharpe([r for r in daily if r != 0.0])

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("TWR (total)", f"{twr*100:+.1f}%")
        c2.metric("Annualized", f"{ann*100:+.1f}%" if ann is not None
                  else "window < 30d")
        c3.metric("Max drawdown", f"{dd*100:.1f}%")
        c4.metric("Sharpe", f"{sh['sharpe']:.2f} ± {sh['se']:.2f}"
                  if sh else "n too small")
        st.caption("Sharpe shown with its standard error — at this sample "
                   "size the error bar is the headline. A Sharpe whose ± "
                   "spans zero is indistinguishable from luck.")

        with st.expander("Money-weighted view (XIRR): did your TIMING help?"):
            st.markdown(
                """XIRR lets your cash-flow timing count. **TWR > XIRR** means
good picks, badly timed money; **XIRR > TWR** means your adds/trims were
themselves adding value."""
            )
            flows = [(pd.to_datetime(d).date(), -f)
                     for d, f in zip(ps["dates"], ps["flows"]) if f != 0.0]
            flows.append((pd.to_datetime(ps["dates"][-1]).date(),
                          ps["values"][-1]))
            mwr = R.xirr(flows)
            st.metric("XIRR (annualized, money-weighted)",
                      f"{mwr*100:+.1f}%" if mwr is not None else "undefined")

    if st.button("↻ Refresh full price history (yfinance)"):
        first = con.execute(
            "SELECT MIN(opened_on) d FROM lots WHERE is_baseline=0"
        ).fetchone()["d"]
        lookback = 400
        if first:
            from datetime import date as _d
            lookback = max(400, (_d.today() - _d.fromisoformat(first)).days + 10)
        tickers = sorted({r["ticker"] for r in con.execute(
            "SELECT DISTINCT ticker FROM lots WHERE is_baseline=0")} | {"SPY"})
        with st.spinner(f"Fetching {len(tickers)} tickers × {lookback} days…"):
            rep = marketdata.refresh_prices(con, tickers, lookback_days=lookback)
        st.toast(f"{rep['rows']} rows cached."
                 + (f" Failed: {', '.join(rep['failed'])}" if rep["failed"] else ""))
        st.rerun()


# ===========================================================================
# SCREEN 5 — Scorecards (decisions vs the road not taken)
# ===========================================================================
elif page == "Scorecards":
    st.header("Decision scorecards")

    rc = CF.rotation_scorecard(con)
    if rc["pending_links"]:
        st.warning(f"{rc['pending_links']} proceeds links still unreviewed — "
                   "the rotation scorecard below only shows CONFIRMED links, "
                   "so it's currently a partial picture. Drain the queue for "
                   "the full one.")

    tab_buy, tab_sell, tab_rot, tab_conv = st.tabs(
        ["Buys (alpha)", "Sells (3 grades)", "Rotations", "Conviction"])

    # ---- Buys ----
    with tab_buy:
        with st.expander("How buys are graded"):
            st.markdown(
                """Each closed lot's return vs **SPY over the identical
window** — same dollars, same dates. The difference is *alpha*: what your
decision added over doing nothing interesting. A +30% trade during a +35%
SPY run graded *worse* than boring — that's the point."""
            )
        g = CF.grade_closures(con)
        if g["skipped_no_spy"]:
            st.caption(f"{g['skipped_no_spy']} closures skipped — SPY prices "
                       "missing for their windows (refresh full history on "
                       "the Performance page).")
        if g["rows"]:
            df = pd.DataFrame(g["rows"])
            df_show = pd.DataFrame({
                "Ticker": df["ticker"], "Held (d)": df["days"],
                "My return %": (df["ret"] * 100).round(1),
                "SPY same window %": (df["spy_ret"] * 100).round(1),
                "Alpha %": (df["alpha"] * 100).round(1),
                "P&L $": df["pnl"].round(2),
                "Conv.": df["conviction"],
                "Forced": df["forced"],
            })
            st.dataframe(df_show, width="stretch", hide_index=True)
            disc = df[~df["forced"]]
            if len(disc):
                st.metric("Mean alpha (discretionary)",
                          f"{disc['alpha'].mean()*100:+.1f}% "
                          f"(n={len(disc)})")
        else:
            st.info("No gradeable closures yet.")

    # ---- Sells ----
    with tab_sell:
        with st.expander("How sells are graded (three ways, never pooled)"):
            st.markdown(
                """**vs hold**: return-points selling gained over keeping the
shares until today (negative = it kept going up without you).
**vs SPY**: did the boring default beat what you left? **30/90d**: the
pure timing grade — what the stock did right after you exited.

**Forced sells show timing only.** Needing cash isn't an investment
opinion, and grading it as one is how stats lie (design rule #4)."""
            )
        gs = CF.grade_sells(con)
        if gs["rows"]:
            recs = []
            for r in gs["rows"]:
                fmt = lambda v: f"{v*100:+.1f}%" if v is not None else "—"
                recs.append({
                    "Sold": r["sold_on"], "Ticker": r["ticker"],
                    "Proceeds $": round(r["proceeds"], 0),
                    "vs hold": "n/a (forced)" if r["forced"] else fmt(r["vs_hold"]),
                    "vs SPY": "n/a (forced)" if r["forced"] else fmt(r["vs_spy"]),
                    "30d after": fmt(r["move_30d"]),
                    "90d after": fmt(r["move_90d"]),
                })
            st.dataframe(pd.DataFrame(recs), width="stretch", hide_index=True)
            st.caption(f"Counterfactuals measured to {gs['asof']}. "
                       f"{gs['skipped_no_prices']} sells lacked price data.")
        else:
            st.info("No gradeable sells yet — refresh price history first.")

    # ---- Rotations ----
    with tab_rot:
        with st.expander("How rotations are graded"):
            st.markdown(
                """Your founding insight, as a number: for each **confirmed**
sell, the destination's return since the rotation minus the sold ticker's
return since the rotation. A sell that funded several things is graded
**once**, on the dollar-weighted return: Σ(amount × return) / Σ amount. Positive = the money moved
to a better home. CASH counts as 0% (interest ignored — flagged, not
hidden). EXTERNAL rows aren't here: that money left investing and only
gets the timing grade in the Sells tab.

**Failure modes**: a split with no dollar amounts is refused, not guessed.
**Est. split** means the amounts were divided up by what each buy cost, so
the weights are approximate. Sells made on the same day into the same buys
are really one decision, so the count below overstates how much evidence
you have."""
            )
        for key, why in [
            ("unsized_splits", "went to several places with no dollar amounts"),
            ("amount_mismatch", "have amounts that don't add up to the sale"),
            ("partly_reviewed", "have links still waiting for review"),
            ("skipped", "are missing prices"),
        ]:
            if rc[key]:
                st.caption(f"Not graded: {rc[key]} sell(s) that {why}.")
        if rc["rows"]:
            df = pd.DataFrame(rc["rows"])
            st.dataframe(pd.DataFrame({
                "Date": df["date"], "Sold": df["sold"], "Into": df["dest"],
                "$ routed": df["amount"].round(0),
                "Est. split": df["estimated"],
                "Dest since %": (df["dest_ret"] * 100).round(1),
                "If held %": (df["stay_ret"] * 100).round(1),
                "Rotation alpha %": (df["rotation_alpha"] * 100).round(1),
            }), width="stretch", hide_index=True)
            wins = (df["rotation_alpha"] > 0).sum()
            st.metric("Sells whose proceeds beat staying put",
                      f"{wins} of {len(df)}")
        else:
            st.info("No confirmed rotations with price coverage yet.")

    # ---- Conviction ----
    with tab_conv:
        with st.expander("What this tests"):
            st.markdown(
                """Mean alpha by conviction level, discretionary closures
only. If the bars don't rise with conviction, your gut rating is
decoration. **Mind the n under each bar** — a bucket of 2 trades is an
anecdote wearing a chart's clothes. Phase 4 puts confidence intervals on
this properly."""
            )
        cal = CF.conviction_calibration(CF.grade_closures(con)["rows"])
        if cal:
            df = pd.DataFrame(cal)
            df["label"] = df.apply(
                lambda r: f"conv {r['conviction']} (n={r['n']})", axis=1)
            st.bar_chart(df.set_index("label")["mean_alpha"])
        else:
            st.info("No conviction-tagged discretionary closures yet.")


# ===========================================================================
# SCREEN 6 — Regression (Phase 4: beliefs meet confidence intervals)
# ===========================================================================
elif page == "Regression":
    import plotly.graph_objects as go
    FEATURES_LABEL = {k: v["label"] + ("" if v["at_entry"] else " ⚠ hindsight")
                      for k, v in HYP.FEATURES.items()}

    st.header("Regression — what predicts your alpha?")

    ds = HYP.build_dataset(con)
    rows = ds["rows"]
    excl = ds["excluded"]
    excl_bits = [f"{v} {k.replace('_', ' ')}" for k, v in excl.items() if v]
    st.caption(
        f"{len(rows)} usable closures"
        + (f" · excluded: {', '.join(excl_bits)}" if excl_bits else "")
    )

    if len(rows) < 3:
        st.info("Fewer than 3 usable closures — close some trades (and make "
                "sure SPY price history is refreshed on the Performance "
                "page) before this screen can say anything honest.")
    else:
        tab_data, tab_conv, tab_reg, tab_hyp = st.tabs(
            ["Dataset", "Conviction ± CI", "Regression", "Hypothesis"])

        # ---- Dataset ----
        with tab_data:
            with st.expander("What counts as an observation? (how this works)"):
                st.markdown(
                    """One row per **known-basis, discretionary** closure. The
target is that closure's **alpha** — your fill-to-fill return minus SPY's
return over the identical window. Features are what you knew **at entry**:
conviction, thesis, position size, and the snapshot (VIX, momentum,
% off 52-week high) captured when you logged the buy.

**Exclusions are counted, never silent**: unknown cost basis has no return
to regress on; forced sells didn't choose their window, so their alpha
would grade your wedding, not your judgment; hypotheticals never held real
dollars. `days_held` is available but flagged — it isn't knowable at entry,
so it belongs in self-diagnosis, never in a screener."""
                )
            df = pd.DataFrame(rows)
            show = ["ticker", "opened_on", "closed_on", "alpha", "ret",
                    "spy_ret", "conviction", "thesis", "days_held",
                    "position_size", "vix", "mom_30d", "mom_90d",
                    "pct_off_52w_high"]
            st.dataframe(df[show], width='stretch', hide_index=True)
            n_snap = int(df["vix"].notna().sum())
            if n_snap < len(df):
                st.caption(f"{len(df) - n_snap} rows pre-date snapshot capture "
                           "(Phase 2 started it) — they drop only from models "
                           "that use snapshot features.")

        # ---- Conviction ± CI ----
        with tab_conv:
            with st.expander("Why the error bars are the chart (how this works)"):
                st.markdown(
                    """Phase 3's conviction chart showed bucket means and warned
you to *mind the n*. This is that warning made visual: each bar now carries
a **95% t-interval** (mean ± t·s/√n). If an interval crosses zero, that
bucket hasn't demonstrated positive alpha; if two intervals overlap
heavily, the data can't rank those conviction levels. Buckets under n=3
get **no bar at all** — an error bar on two points is fiction."""
                )
            cal = HYP.conviction_calibration_ci(rows)
            if not cal:
                st.info("No conviction-tagged closures yet.")
            else:
                fig = go.Figure()
                xs = [f"conv {c['conviction']} (n={c['n']})" for c in cal]
                ys = [c["mean_alpha"] for c in cal]
                errs = [
                    (c["ci_high"] - c["mean_alpha"]) if c["ci_high"] is not None
                    else None for c in cal
                ]
                fig.add_bar(
                    x=xs, y=ys,
                    error_y={"type": "data",
                             "array": [e if e is not None else 0 for e in errs],
                             "visible": True},
                )
                fig.add_hline(y=0.0, line_dash="dot")
                fig.update_layout(yaxis_tickformat="+.0%",
                                  yaxis_title="mean alpha vs SPY",
                                  margin=dict(t=20))
                st.plotly_chart(fig, width='stretch')
                small = [c for c in cal if c["ci_low"] is None]
                if small:
                    st.caption("No interval drawn for: " + ", ".join(
                        f"conviction {c['conviction']} (n={c['n']})"
                        for c in small) + " — under n=3.")

        # ---- Regression ----
        with tab_reg:
            with st.expander("OLS, robust errors, and walk-forward (how this works)"):
                st.markdown(
                    """**OLS** finds the weights minimizing squared prediction
error: solve (X'X)b = X'y — built by hand in `stocktool/ols.py`, verified
against statsmodels in the tests. **The confidence interval is the
answer**: a coefficient whose 95% CI spans zero has not been shown to
matter, whatever its sign. Errors are **HC1-robust** — a 2-day trade and a
2-year trade aren't equally noisy, and classical errors pretend they are.

**Guardrails** (the model refuses rather than flatters): max 4 features,
at least 10 residual degrees of freedom, collinear features rejected by
name. **Walk-forward**: fit on your earliest 70% of buys, predict the
rest — split by *time*, never randomly, because random splits leak the
future into the past. Failing to beat "predict the average" out of sample
is a common and honest result at n≈30.

**Failure mode to remember**: even a clean coefficient is a mirror of
~30 past trades, not a forecast."""
                )
            opts = {f: FEATURES_LABEL[f] for f in HYP.FEATURES}
            chosen = st.multiselect(
                "Features (max 4)",
                options=list(opts), format_func=lambda f: opts[f],
                default=["conviction"], max_selections=OLS.MAX_FEATURES,
            )
            hind = [f for f in chosen if not HYP.FEATURES[f]["at_entry"]]
            if hind:
                st.caption("⚠ uses hindsight feature(s): " + ", ".join(hind)
                           + " — fine for self-diagnosis, never for screening.")
            if st.button("Run regression", disabled=not chosen):
                try:
                    r = HYP.run_regression(rows, chosen)
                except OLS.OLSError as e:
                    st.warning(str(e))
                else:
                    if r["dropped_missing"]:
                        st.caption(f"{r['dropped_missing']} rows dropped — "
                                   "missing one of the chosen features.")
                    tbl = pd.DataFrame([{
                        "coefficient": c["name"],
                        "beta": c["beta"],
                        "95% CI": f"[{c['ci_low']:+.4f}, {c['ci_high']:+.4f}]",
                        "robust SE": c["se_robust"],
                        "classical SE": c["se_classical"],
                        "p (robust)": c["p"],
                        "distinguishable from 0?":
                            "no — CI spans zero" if c["spans_zero"] else "yes",
                    } for c in r["coef"]])
                    st.dataframe(tbl, width='stretch', hide_index=True)
                    c1, c2, c3 = st.columns(3)
                    c1.metric("n", r["n"])
                    c2.metric("R²", f"{r['r2']:.3f}")
                    c3.metric("adj. R²", f"{r['adj_r2']:.3f}")
                    wf = r["walk_forward"]
                    st.subheader("Walk-forward check")
                    if "skipped" in wf:
                        st.info(wf["skipped"])
                    else:
                        st.write(
                            f"Fit on {wf['n_train']} trades opened before "
                            f"{wf['split_date']}, predicted the next "
                            f"{wf['n_test']}. Model RMSE "
                            f"**{wf['rmse_model']:.4f}** vs "
                            f"predict-the-mean **{wf['rmse_naive']:.4f}** — "
                            + ("**beats the baseline** (a portable pattern)."
                               if wf["beats_baseline"] else
                               "**does not beat the baseline**: whatever fit "
                               "in-sample didn't carry forward. That's the "
                               "guardrail working, not the tool failing.")
                        )

        # ---- Hypothesis ----
        with tab_hyp:
            with st.expander("How a belief becomes a test (how this works)"):
                st.markdown(
                    """State a belief as a filter — e.g. *conviction ≥ 4 AND
thesis = China*. The trades matching it are compared against all the rest
with **Welch's t-test** (no equal-variance assumption — your China trades
and your index swaps aren't equally noisy). The output is the difference
in mean alpha **with its interval**. Three honest outcomes: *not testable*
(under 3 per side), *consistent with luck* (interval spans zero), or
*supported* — always with the caveat that you picked this hypothesis after
seeing some of these trades."""
                )
            hc1, hc2 = st.columns(2)
            use_conv = hc1.checkbox("Filter by minimum conviction")
            min_conv = hc1.slider("conviction ≥", 1, 5, 4,
                                  disabled=not use_conv)
            thesis_pick = hc2.selectbox(
                "Thesis (optional)", ["(any)"] + ds["thesis_values"])
            tickers = sorted({row["ticker"] for row in rows})
            ticker_pick = hc2.selectbox("Ticker (optional)",
                                        ["(any)"] + tickers)
            spec = {}
            if use_conv:
                spec["min_conviction"] = min_conv
            if thesis_pick != "(any)":
                spec["thesis"] = thesis_pick
            if ticker_pick != "(any)":
                spec["ticker"] = ticker_pick
            st.write(f"**Hypothesis:** trades where "
                     f"*{HYP.describe_spec(spec)}* have different alpha "
                     "than the rest.")
            if st.button("Test it", disabled=not spec):
                out = HYP.test_hypothesis(rows, spec)
                m1, m2 = st.columns(2)
                m1.metric("Matching trades", out["n_group"])
                m2.metric("Everything else", out["n_rest"])
                if not out["testable"]:
                    st.info(out["verdict"])
                elif out["welch"]["spans_zero"]:
                    st.warning(out["verdict"])
                else:
                    st.success(out["verdict"])


# ===========================================================================
# SCREEN 7 — Screener & factors (Phase 5: interrogate history BEFORE trading)
# ===========================================================================
elif page == "Screener":
    st.header("Screener & factor loadings")
    tab_cand, tab_fact = st.tabs(["Candidate screener", "Factor loadings"])

    # ---- Candidate screener ----
    with tab_cand:
        with st.expander("What this is — and pointedly is not (how this works)"):
            st.markdown(
                """Give it a ticker and your planned conviction; it fetches
today's context (momentum, VIX, distance off the 52-week high) exactly the
way a decision snapshot would, then asks: **what did MY OWN past decisions
with a similar profile go on to do vs SPY?**

Two answers come back, and they answer different questions:
* the **regression view** — predicted alpha from the Phase 4 model, with
  **two intervals**: one for the *average* trade with this profile (is
  there an edge at all?) and a much wider one for *a single* trade (where
  might THIS one land?). Staring at the narrow interval while making one
  trade is the classic misread.
* the **comparables view** — the nearest past trades in feature space,
  no linearity assumed. When the two views disagree, believe neither and
  read the rows.

**Hard rule**: only features knowable at entry may appear here. Phase 4's
⚠ hindsight flag was a warning; in a screener it's a wall — the engine
refuses `days_held` outright.

**Failure mode**: this is a mirror of a few dozen of your own past trades,
not a market model. It describes your history. It does not recommend."""
            )

        c1, c2, c3 = st.columns([1, 1, 2])
        tkr = c1.text_input("Ticker", placeholder="e.g. NVDA").strip().upper()
        conv = c2.slider("Planned conviction", 1, 5, 3)
        feats = c3.multiselect(
            "Features (max 4, at-entry only)",
            options=SCR.SCREEN_FEATURES,
            format_func=lambda f: HYP.FEATURES[f]["label"],
            default=SCR.DEFAULT_FEATURES,
            max_selections=OLS.MAX_FEATURES,
        )
        pos = st.number_input("Planned position ($, optional — only used if "
                              "'Position size' is a chosen feature)",
                              min_value=0.0, value=0.0, step=500.0)

        if st.button("Fetch today's context & profile it",
                     disabled=not (tkr and feats)):
            with st.spinner(f"Fetching context for {tkr}…"):
                snap = marketdata.compute_snapshot(tkr)
            cand = SCR.candidate_from_snapshot(snap, conv, pos or None)
            try:
                prof = SCR.profile(con, cand, feats)
            except OLS.OLSError as e:
                st.session_state["screener_out"] = {"error": str(e),
                                                    "ticker": tkr,
                                                    "snap": snap}
            else:
                st.session_state["screener_out"] = {"error": None,
                                                    "ticker": tkr,
                                                    "snap": snap,
                                                    "prof": prof}

        out = st.session_state.get("screener_out")
        if out:
            snap = out["snap"]
            st.subheader(f"{out['ticker']} — context fetched")
            m1, m2, m3, m4 = st.columns(4)
            fmt = lambda v, pct=True: ("—" if v is None
                                       else f"{v:+.1%}" if pct else f"{v:.1f}")
            m1.metric("30-day momentum", fmt(snap.get("mom_30d")))
            m2.metric("90-day momentum", fmt(snap.get("mom_90d")))
            m3.metric("% off 52w high", fmt(snap.get("pct_off_52w_high")))
            m4.metric("VIX", fmt(snap.get("vix_close"), pct=False))
            if out["error"]:
                st.warning(out["error"])
            else:
                prof = out["prof"]
                lo_m, hi_m = prof["ci_mean"]
                lo_s, hi_s = prof["ci_single"]
                st.subheader("Regression view")
                st.metric("Historical profile alpha (vs SPY, per closure)",
                          f"{prof['pred_alpha']:+.1%}")
                st.write(
                    f"95% interval on the **average** trade with this "
                    f"profile: **[{lo_m:+.1%}, {hi_m:+.1%}]** · on a "
                    f"**single** trade: **[{lo_s:+.1%}, {hi_s:+.1%}]** "
                    f"(n={prof['n']}"
                    + (f", {prof['dropped_missing']} rows dropped for "
                       f"missing features" if prof["dropped_missing"] else "")
                    + ")"
                )
                wf = prof["walk_forward"]
                if "skipped" in wf:
                    st.caption(f"Walk-forward: {wf['skipped']}")
                else:
                    st.caption(
                        "Walk-forward: the underlying model "
                        + ("**beats**" if wf["beats_baseline"]
                           else "**does not beat**")
                        + " predict-the-average on your most recent "
                          f"{wf['n_test']} trades — "
                        + ("some portability."
                           if wf["beats_baseline"] else
                           "treat the point estimate as decoration.")
                    )
                comp = prof["comparables"]
                st.subheader("Comparables view")
                if comp["rows"]:
                    mc = comp["mean_ci"]
                    if mc:
                        st.write(
                            f"Your {len(comp['rows'])} most similar past "
                            f"trades averaged **{mc['mean']:+.1%}** alpha, "
                            f"95% CI [{mc['ci_low']:+.1%}, "
                            f"{mc['ci_high']:+.1%}]."
                        )
                    cdf = pd.DataFrame(comp["rows"])
                    st.dataframe(cdf, width='stretch', hide_index=True)
                    if comp["zero_variance"]:
                        st.caption("No distance information from: "
                                   + ", ".join(comp["zero_variance"])
                                   + " (constant across your history).")
                st.info(
                    f"A mirror of n={prof['n']} of your own past decisions — "
                    "a description of your history, **not** a forecast and "
                    "**not** a recommendation."
                )

    # ---- Factor loadings ----
    with tab_fact:
        with st.expander("Renting exposure vs picking stocks (how this works)"):
            st.markdown(
                """Each closed trade's daily excess return is regressed on the
three **Fama-French factors**: market (Mkt-RF), size (SMB, small minus
big), and value (HML, high minus low book/market).

    r − rf = a + b·(Mkt−RF) + s·SMB + h·HML + noise

The betas are exposures you could have **rented** with an index tilt; the
intercept `a` — annualized here as α/yr — is what's left, the only part
plausibly attributable to picking *that* stock. A trade can beat SPY
handily and still show α≈0: the win was a style bet in a costume.

**Intuition**: alpha-vs-SPY (Scorecards) asks *did it work?* — this asks
*why did it work?*

**Failure modes**: needs ≥30 overlapping trading days (shorter windows are
refused, not estimated); factor data publishes with a lag of weeks, so
recent closures are excluded and counted; betas on a single trade are
noisy — the interval on α is the honest output, and a ' · ' marks
exposures whose CI spans zero."""
            )
        cov = FF.factor_coverage(con)
        if cov:
            st.caption(f"Factor cache: {cov['start']} → {cov['end']} "
                       f"({cov['n']:,} trading days).")
        else:
            st.info("No factor data cached yet — fetch it below (one small "
                    "download from Ken French's data library).")

        if st.button("↻ Refresh Fama-French factors (Dartmouth)"):
            with st.spinner("Downloading daily 3-factor file…"):
                rep = FF.refresh_factors(con)
            if rep["error"]:
                st.warning(rep["error"])
            else:
                st.toast(f"{rep['rows']:,} factor days cached "
                         f"({rep['start']} → {rep['end']}).")
                st.rerun()

        if cov:
            out = FF.closure_loadings(con)
            excl_bits = [f"{v} {k.replace('_', ' ')}"
                         for k, v in out["excluded"].items() if v]
            if excl_bits:
                st.caption("Excluded: " + ", ".join(excl_bits)
                           + (f" · factor data ends {out['factors_end']}"
                              if out["factors_end"] else ""))
            if not out["rows"]:
                st.info("No closures with ≥30 days of overlapping price and "
                        "factor coverage yet. Refresh full price history on "
                        "the Performance page, and factors above.")
            else:
                def _b(row, k):
                    v = row[f"beta_{k}"]
                    return f"{v:+.2f}" + (" ·" if row[f"beta_{k}_spans_zero"]
                                          else "")
                fdf = pd.DataFrame([{
                    "ticker": r["ticker"],
                    "window": f"{r['opened_on']} → {r['closed_on']}",
                    "days": r["n_days"],
                    "α/yr": f"{r['alpha_annual']:+.1%} "
                            f"[{r['alpha_annual_ci_low']:+.1%}, "
                            f"{r['alpha_annual_ci_high']:+.1%}]",
                    "β market": _b(r, "mkt_rf"),
                    "β size": _b(r, "smb"),
                    "β value": _b(r, "hml"),
                    "R²": f"{r['r2']:.2f}",
                } for r in out["rows"]])
                st.dataframe(fdf, width='stretch', hide_index=True)
                st.caption("' · ' = 95% CI spans zero (exposure not "
                           "distinguishable from none). α/yr is the "
                           "intercept × 252 with its interval — the "
                           "interval is the answer.")


# ===========================================================================
# SCREEN 8 — Options (Phase 6: analyzer + paper journal, NEVER an executor)
# ===========================================================================
elif page == "Options":
    import plotly.graph_objects as go

    st.header("Options — volatility analyzer & paper journal")
    st.caption("Analysis and paper trades only. This screen prices and "
               "grades hypotheticals; it does not place, route, or "
               "recommend trades, and never will.")

    tab_screen, tab_lab, tab_new, tab_journal = st.tabs(
        ["Vol screener", "Greeks lab", "New paper trade", "Paper journal"])

    # ---- Vol screener ----
    with tab_screen:
        learn("IV vs RV, term structure, and the earnings pattern", """
**Realized vol (RV)** is what the stock did: the annualized stdev of its
daily log returns (hand-computed in `stocktool/optionsdata.py` from the
price cache). **Implied vol (IV)** is what the market charges: the sigma
that makes Black-Scholes match an option's quote. **IV30/RV30 > 1** means
the market is charging more for the next 30 days than the last 30
delivered. Persistently, it does — the *variance risk premium* — which is
the documented edge behind selling vol around events, and the rare violent
exceptions are why that edge is not free money.

**Term structure**: ATM IV per expiry. Before a known event the front
expiries must cram the whole move into a few days, so near IV spikes above
far IV — an **inverted** structure. After the event the front collapses:
the **IV crush**, the actual mechanism a short-vol earnings trade bets on.

**Expected move** = S·IV·√(days/365) — annualized vol unwound to the
event horizon; the ATM straddle's price is the same bet quoted directly
(≈0.8× the formula, which is √(2/π) in disguise). Comparing either to the
ticker's *own historical* post-earnings moves shows whether the market has
tended to over- or under-price this name's events.

**Failure modes**: thin chains give junk IVs (quality-filtered and counted
below, never averaged in); Yahoo's calendar reschedules; and a pattern
matching a famous screener is a **description of current pricing, not a
signal** — nothing on this screen recommends a trade.""")

        c1, c2 = st.columns([1, 3])
        otkr = c1.text_input("Ticker", key="opt_tkr",
                             placeholder="e.g. NVDA").strip().upper()
        if c2.button("↻ Fetch chain + earnings + prices (yfinance)",
                     disabled=not otkr):
            with st.spinner(f"Fetching {otkr} option chain (one call per "
                            "expiry — this is the slow one)…"):
                crep = OD.refresh_chain(con, otkr)
                erep = OD.refresh_earnings(con, otkr)
                prep = marketdata.refresh_prices(
                    con, [otkr],
                    lookback_days=marketdata.full_history_lookback(con))
            bits = []
            bits.append(f"chain: {crep['rows']} quotes / "
                        f"{crep['expiries']} expiries"
                        + (f" (error: {crep['error']})" if crep["error"]
                           else ""))
            bits.append(f"earnings: {erep['rows']} dates"
                        + (f" ({erep['error']})" if erep["error"] else ""))
            bits.append(f"prices: {prep['rows']} rows")
            st.toast(" · ".join(bits))

        if otkr:
            ts = OD.term_structure(con, otkr)
            if not ts["points"]:
                st.info(f"No usable cached chain for {otkr} — fetch above. "
                        "(If you just fetched and still see this, every "
                        "quote failed the quality filter: thin market or "
                        "closed session.)")
            else:
                today = pd.Timestamp.today().date().isoformat()
                if ts["on_date"] != today:
                    st.warning(f"Chain snapshot is from {ts['on_date']}, "
                               "not today — IV numbers below are stale "
                               "until you refresh.")
                iv30 = OD.interpolate_iv(ts["points"], 30)
                rv30 = OD.realized_vol(con, otkr, 30, ts["on_date"])
                slope = OD.term_slope(ts["points"])
                ne = OD.next_earnings(con, otkr, ts["on_date"])

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("IV30 (interpolated ATM)",
                          f"{iv30:.1%}" if iv30 is not None
                          else "no 30d bracket")
                m2.metric("RV30 (trailing realized)",
                          f"{rv30:.1%}" if rv30 is not None
                          else "needs 31 cached closes")
                m3.metric("IV30 / RV30",
                          f"{iv30 / rv30:.2f}"
                          if iv30 is not None and rv30 else "—")
                m4.metric("Days to earnings",
                          ne["days"] if ne else "none cached")

                # ---- term structure chart ----
                fig = go.Figure()
                fig.add_scatter(x=[p["dte"] for p in ts["points"]],
                                y=[p["atm_iv"] for p in ts["points"]],
                                mode="lines+markers",
                                hovertext=[p["expiry"]
                                           for p in ts["points"]])
                fig.update_layout(xaxis_title="days to expiry",
                                  yaxis_title="ATM implied vol",
                                  yaxis_tickformat=".0%", margin=dict(t=20),
                                  height=320)
                st.plotly_chart(fig, width="stretch")
                excl = ts["excluded_quotes"]
                if excl or ts["excluded_expiries"]:
                    st.caption(
                        "Quote quality: excluded "
                        + ", ".join(f"{v} {k.replace('_', ' ')}"
                                    for k, v in excl.items())
                        + (f" · {ts['excluded_expiries']} whole expiries "
                           "had no usable ATM quote"
                           if ts["excluded_expiries"] else "") + ".")

                # ---- the pattern, described not recommended ----
                if iv30 is not None and rv30 and slope:
                    ratio = iv30 / rv30
                    rich = ratio >= 1.25
                    inv = slope["inverted"]
                    st.subheader("The short-vol earnings pattern")
                    st.write(
                        f"IV30/RV30 = **{ratio:.2f}** "
                        f"({'≥' if rich else '<'} the 1.25 the referenced "
                        f"screener uses) · term slope = "
                        f"**{slope['slope_per_day']:+.4f}/day** "
                        f"({'inverted' if inv else 'not inverted'}: front "
                        f"{slope['front_dte']}d @ {slope['front_iv']:.1%} "
                        f"vs {slope['back_dte']}d @ {slope['back_iv']:.1%})."
                    )
                    if rich and inv:
                        st.info("Both elements of the pattern are present "
                                "in current pricing. That is a description "
                                "of today's premium, **not** a signal — the "
                                "edge it points at carries rare, large tail "
                                "losses, which is why the referenced "
                                "strategy uses defined-risk structures.")
                    else:
                        st.caption("Pattern not (fully) present in current "
                                   "pricing.")

                # ---- expected move vs this ticker's own history ----
                st.subheader("Expected move vs this ticker's history")
                pick = st.selectbox(
                    "Expiry to read the market's bet from",
                    options=[p["expiry"] for p in ts["points"]],
                    format_func=lambda e: next(
                        f"{e} ({p['dte']}d, ATM IV {p['atm_iv']:.1%})"
                        for p in ts["points"] if p["expiry"] == e))
                p = next(q for q in ts["points"] if q["expiry"] == pick)
                em = OM.expected_move(ts["spot"], p["atm_iv"],
                                      max(p["dte"], 0))
                strad = OD.atm_straddle_price(con, otkr, pick, ts["on_date"])
                c1, c2, c3 = st.columns(3)
                c1.metric("Formula: S·IV·√(d/365)",
                          f"±${em:,.2f} ({em / ts['spot']:.1%})")
                if strad:
                    c2.metric(f"ATM straddle @ {strad['strike']:g}",
                              f"${strad['price']:,.2f} "
                              f"({strad['price'] / ts['spot']:.1%})")
                else:
                    c2.metric("ATM straddle", "no two-sided quote")
                moves = OD.post_earnings_moves(con, otkr)
                if moves["rows"]:
                    absm = sorted(abs(r["move"]) for r in moves["rows"])
                    med = absm[len(absm) // 2]
                    c3.metric(f"Median |earnings move| (n={len(absm)})",
                              f"{med:.1%}")
                    hist = pd.DataFrame(moves["rows"])
                    hist["move"] = (hist["move"] * 100).round(2)
                    st.dataframe(
                        hist.rename(columns={"earnings_on": "earnings",
                                             "move": "move %"}),
                        width="stretch", hide_index=True)
                    st.caption(
                        "Moves bracket the earnings date (last close before "
                        "→ first close after): the window always contains "
                        "the reaction but adds one ordinary day's drift — "
                        "a flagged approximation, slightly widening moves. "
                        + (", ".join(f"{v} excluded ({k.replace('_', ' ')})"
                                     for k, v in moves["excluded"].items()
                                     if v) or ""))
                else:
                    c3.metric("Median |earnings move|", "no history cached")
                    st.caption("Fetch earnings + make sure price history "
                               "covers the dates (Performance page has the "
                               "full-history refresh).")

    # ---- Greeks lab ----
    with tab_lab:
        learn("Black-Scholes and its Greeks", """
**The price** (module docstring of `stocktool/options_math.py` has the
full story): assume log-normal returns at constant vol and continuous
frictionless hedging, and a European option has exactly one
arbitrage-free price — `S·e^(−qT)·N(d1) − K·e^(−rT)·N(d2)` for a call.
Your directional opinion does not appear in it; the hedge removes it.

**The Greeks are its derivatives** — each answers one "what if":
* **delta** dV/dS — share-equivalent exposure; also ≈ P(finishes ITM)
* **gamma** d²V/dS² — how fast delta changes; the hedge's own risk
* **vega** dV/dσ — exposure to the vol guess being wrong (per vol point
  here)
* **theta** dV/dt — the rent: value bleeding per day as expiry nears
* **rho** dV/dr — rate sensitivity; tiny for short-dated equity options

**Assumptions vs reality**: returns have fat tails (hence the smile), vol
isn't constant (hence the term structure), US options allow early exercise
(the formula slightly under-prices deep-ITM puts / pre-dividend calls).
Every violation is *visible as* a deviation from this baseline — which is
why the baseline is worth knowing cold.

**N(x) is hand-built** (Taylor series + the same Lentz continued fraction
`ols.py` used for the incomplete beta), pinned to `math.erf` at ~1e-15 in
the tests, and the whole surface is cross-checked against py_vollib.""")

        with st.form("greeks_lab"):
            c1, c2, c3 = st.columns(3)
            g_spot = c1.number_input("Spot", min_value=0.01, value=100.0)
            g_strike = c2.number_input("Strike", min_value=0.01, value=100.0)
            g_days = c3.number_input("Calendar days to expiry", min_value=1,
                                     value=30, step=1)
            c4, c5, c6, c7 = st.columns(4)
            g_vol = c4.number_input("Vol (σ, e.g. 0.40)", min_value=0.001,
                                    value=0.40, format="%.3f")
            g_r = c5.number_input("Risk-free r", value=0.04, format="%.3f")
            g_q = c6.number_input("Dividend yield q", value=0.0,
                                  format="%.3f")
            g_type = c7.selectbox("Type", ["CALL", "PUT"])
            if st.form_submit_button("Price it"):
                T = g_days / OM.DAYS_PER_YEAR
                try:
                    px = OM.bs_price(g_spot, g_strike, T, g_vol, g_type,
                                     g_r, g_q)
                    gk = OM.greeks(g_spot, g_strike, T, g_vol, g_type,
                                   g_r, g_q)
                except OM.OptionMathError as e:
                    st.error(str(e))
                else:
                    st.metric("Black-Scholes price", f"${px:,.4f}")
                    st.dataframe(pd.DataFrame([{
                        "delta": round(gk["delta"], 4),
                        "gamma": round(gk["gamma"], 5),
                        "vega (per vol pt)": round(gk["vega"] / 100, 4),
                        "theta ($/day)": round(gk["theta"] / 365, 4),
                        "rho (per 1% rate)": round(gk["rho"] / 100, 4),
                    }]), width="stretch", hide_index=True)

        learn("Solving for implied vol (the educational inverse)", """
The chain's IV column is Yahoo solving this same problem server-side; this
panel exists so that number is never a black box. Given a price, Newton-
Raphson walks sigma until Black-Scholes reproduces it — vega is the
derivative, so each step is `σ ← σ − (BS(σ) − price)/vega` — with a
bisection fallback that cannot diverge. **Deliberately redundant with the
live chain IV.** A `None` means no vol explains that price (below
intrinsic / above the ceiling): a junk or stale quote, and the honest
answer is "no solution", not a number.""")
        with st.form("iv_solver"):
            c1, c2, c3, c4, c5 = st.columns(5)
            s_price = c1.number_input("Observed price", min_value=0.0,
                                      value=6.86)
            s_spot = c2.number_input("Spot", min_value=0.01, value=100.0,
                                     key="ivs_spot")
            s_strike = c3.number_input("Strike", min_value=0.01, value=100.0,
                                       key="ivs_strike")
            s_days = c4.number_input("Days", min_value=1, value=30, step=1,
                                     key="ivs_days")
            s_type = c5.selectbox("Type", ["CALL", "PUT"], key="ivs_type")
            if st.form_submit_button("Solve for σ"):
                iv = OM.implied_vol(s_price, s_spot, s_strike,
                                    s_days / OM.DAYS_PER_YEAR, s_type)
                if iv is None:
                    st.warning("No volatility explains that price — it sits "
                               "outside the no-arbitrage band (stale/junk "
                               "quote, or a typo).")
                else:
                    st.metric("Implied vol", f"{iv:.2%}")

    # ---- New paper trade ----
    with tab_new:
        learn("Why paper trades, and why legs", """
Same discipline as the stock ledger: log the position **and what you
believed** (thesis, conviction) at the only moment beliefs exist. The
open and close each freeze an IV/RV snapshot, because a vol trade's real
bet — the IV crush — can't be reconstructed later.

**Structures** (leg geometry is validated, a mislabeled straddle is
rejected): a **CALENDAR** sells near-term vol and buys far-term at the
same strike — short the crush, hedged against the move, defined risk; a
**STRADDLE** sold naked collects the whole premium and wears the whole
tail. The referenced strategy prefers calendars for exactly that reason.

**Sign convention** (the classic P&L bug, so it's stated everywhere):
`open cost` = dollars PAID to open — **negative if you collected a
credit**. `close value` = dollars RECEIVED to close — negative if you
paid to buy back. P&L = close − open. Whole-position dollars, ×100
multiplier included.

Snapshots read the **cache**: fetch the chain on the Vol screener tab
first, or the open snapshot records honest NULLs.""")

        LEG_COUNTS = {"SINGLE_LEG": 1, "VERTICAL": 2, "STRADDLE": 2,
                      "STRANGLE": 2, "CALENDAR": 2, "IRON_CONDOR": 4}
        strat = st.selectbox("Strategy", list(OJ.STRATEGIES))
        n_legs = LEG_COUNTS[strat]
        vocab = entry.thesis_vocab(con)
        with st.form("new_paper_trade", clear_on_submit=True):
            c1, c2, c3 = st.columns(3)
            pt_tkr = c1.text_input("Ticker", key="pt_tkr")
            pt_cost = c2.number_input(
                "Open cost $ (negative = credit collected)", value=0.0,
                step=10.0, format="%.2f")
            pt_conv = c3.slider("Conviction", 1, 5, 3, key="pt_conv")
            legs = []
            for i in range(n_legs):
                l1, l2, l3, l4, l5, l6 = st.columns(6)
                legs.append({
                    "opt_type": l1.selectbox(f"Leg {i+1} type",
                                             ["CALL", "PUT"],
                                             key=f"lt{i}"),
                    "side": l2.selectbox("side", ["LONG", "SHORT"],
                                         key=f"ls{i}"),
                    "qty": l3.number_input("qty", min_value=1, value=1,
                                           step=1, key=f"lq{i}"),
                    "strike": l4.number_input("strike", min_value=0.01,
                                              value=100.0, key=f"lk{i}"),
                    "expiry": l5.date_input("expiry",
                                            key=f"le{i}").isoformat(),
                    "entry_price": l6.number_input("price/sh (0=unknown)",
                                                   min_value=0.0, value=0.0,
                                                   key=f"lp{i}"),
                })
            pt_thesis = st.selectbox("Thesis", ["(new…)"] + vocab,
                                     key="pt_thesis")
            pt_thesis_new = st.text_input("New thesis tag (if new)",
                                          key="pt_thesis_new")
            pt_note = st.text_area("Why? (free text, for future-you)",
                                   key="pt_note")
            if st.form_submit_button("Log paper trade", type="primary"):
                thesis = (pt_thesis_new if pt_thesis == "(new…)"
                          else pt_thesis) or None
                for leg in legs:
                    if leg["entry_price"] == 0.0:
                        leg["entry_price"] = None
                try:
                    tid = OJ.open_paper_trade(
                        con, ticker=pt_tkr, strategy=strat, legs=legs,
                        open_cost=pt_cost, thesis=thesis,
                        conviction=pt_conv, note=pt_note or None)
                except ValueError as e:
                    st.error(str(e))
                else:
                    snap = con.execute(
                        """SELECT * FROM option_vol_snapshots
                           WHERE trade_id=? AND taken_at='OPEN'""",
                        (tid,)).fetchone()
                    st.success(f"Logged paper trade #{tid}.")
                    if snap and snap["iv30"] is not None:
                        st.info(f"Open snapshot: IV30 {snap['iv30']:.1%}"
                                + (f" · RV30 {snap['rv30']:.1%}"
                                   if snap["rv30"] is not None else "")
                                + (f" · earnings in "
                                   f"{snap['days_to_earnings']}d"
                                   if snap["days_to_earnings"] is not None
                                   else ""))
                    else:
                        st.warning("Open vol snapshot has NULLs — no fresh "
                                   "chain in cache. Fetch the chain on the "
                                   "Vol screener tab before logging to "
                                   "capture the crush baseline.")

    # ---- Paper journal ----
    with tab_journal:
        learn("Two grades per trade: P&L and the crush", """
A vol trade contains two claims — "this position will make money" and
"IV will collapse". Grading only P&L conflates them: a short straddle
that profited while IV *rose* won by accident (direction bailed it out);
a calendar that lost a little while IV collapsed had the right thesis in
the wrong wrapper. So every closed trade shows **P&L** *and* **IV crush**
(open IV30 − close IV30, from the frozen snapshots). Trades missing a
snapshot show the crush as absent — counted, never backfilled.""")

        open_trades = OJ.list_trades(con, open_only=True)
        st.subheader(f"Open paper trades ({len(open_trades)})")
        for t in open_trades:
            legs_txt = " / ".join(
                f"{l['side'][0]}{l['qty']} {l['opt_type'][0]}{l['strike']:g} "
                f"{l['expiry']}" for l in t["legs"])
            with st.expander(f"#{t['id']} · {t['opened_on']} · {t['ticker']} "
                             f"{t['strategy']} · {legs_txt} · open cost "
                             f"${t['open_cost']:,.2f}"):
                if t["thesis"] or t["note"]:
                    st.caption(f"{t['thesis'] or ''} — {t['note'] or ''}")
                with st.form(f"close_{t['id']}"):
                    cv = st.number_input(
                        "Close value $ (negative = paid to close)",
                        value=0.0, step=10.0, format="%.2f")
                    cn = st.text_input("Close note (what happened?)")
                    if st.form_submit_button("Close paper trade"):
                        try:
                            OJ.close_paper_trade(con, t["id"],
                                                 close_value=cv,
                                                 note=cn or None)
                            st.rerun()
                        except ValueError as e:
                            st.error(str(e))

        g = OJ.grade_trades(con)
        st.subheader(f"Closed & graded ({len(g['rows'])})")
        if g["missing_crush"]:
            st.caption(f"{g['missing_crush']} trade(s) missing an IV "
                       "snapshot on one end — P&L shown, crush honestly "
                       "absent.")
        if g["rows"]:
            fmt_iv = lambda v: f"{v:.1%}" if v is not None else "—"
            st.dataframe(pd.DataFrame([{
                "id": r["id"], "ticker": r["ticker"],
                "strategy": r["strategy"],
                "opened": r["opened_on"], "closed": r["closed_on"],
                "days": r["days_held"],
                "P&L $": round(r["pnl"], 2),
                "IV30 open": fmt_iv(r["iv30_open"]),
                "IV30 close": fmt_iv(r["iv30_close"]),
                "crush (pp)": (f"{r['iv_crush'] * 100:+.1f}"
                               if r["iv_crush"] is not None else "—"),
                "earnings inside": "yes" if r["held_through_earnings"]
                                   else "no",
                "conv.": r["conviction"],
            } for r in g["rows"]]), width="stretch", hide_index=True)
        else:
            st.info("No closed paper trades yet — nothing to grade.")
