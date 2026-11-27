"""Raw Crunchbase tables -> clean company table and event table.

Events are funding rounds (mapped to tokens) plus one terminal event per company
(IPO, ACQ = acquisition, CLOSE). Amounts are log10(USD); unknown amounts are NaN.
"""
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

from .configs import (BIG_EXIT_LOG10_USD, DATA_END_DATE, EVENT_TOKENS, FUNDING_TOKENS,
                      ROUND_CODE_TO_TOKEN, TERMINAL_TOKENS)

OBJECT_COLUMNS = ["id", "entity_type", "name", "category_code", "status", "founded_at",
                  "closed_at", "country_code", "state_code", "city"]


def load_raw_tables(raw_data_dir: Path) -> Dict[str, pd.DataFrame]:
    raw_data_dir = Path(raw_data_dir)
    funding_rounds = pd.read_csv(raw_data_dir / "funding_rounds.csv", low_memory=False, parse_dates=["funded_at"])
    acquisitions = pd.read_csv(raw_data_dir / "acquisitions.csv", low_memory=False, parse_dates=["acquired_at"])
    ipos = pd.read_csv(raw_data_dir / "ipos.csv", low_memory=False, parse_dates=["public_at"])
    investments = pd.read_csv(raw_data_dir / "investments.csv", low_memory=False)
    objects = pd.read_csv(raw_data_dir / "objects.csv", low_memory=False, usecols=OBJECT_COLUMNS)
    companies = objects[objects.entity_type == "Company"].drop(columns="entity_type").set_index("id")
    companies["founded_at"] = pd.to_datetime(companies.founded_at, errors="coerce")
    companies["closed_at"] = pd.to_datetime(companies.closed_at, errors="coerce")
    relationships = pd.read_csv(raw_data_dir / "relationships.csv", low_memory=False,
                                usecols=["person_object_id", "relationship_object_id", "title"])
    return dict(funding_rounds=funding_rounds, acquisitions=acquisitions, ipos=ipos,
                investments=investments, companies=companies, relationships=relationships)


def recover_missing_ipo_dates(ipos: pd.DataFrame, max_lookups: Optional[int] = None) -> pd.DataFrame:
    """Fill missing IPO dates with the first trading date found on Yahoo Finance.

    Needs internet (run in Colab). Returns one row per looked-up IPO with the recovered
    date (NaT when the lookup failed, e.g. delisted tickers). First trading date is a
    proxy for the listing date and can differ by a few days.
    """
    import yfinance

    missing = ipos[ipos.public_at.isna() & ipos.stock_symbol.notna()].copy()
    if max_lookups is not None:
        missing = missing.head(max_lookups)
    recovered_rows = []
    for _, ipo_row in missing.iterrows():
        exchange_and_ticker = str(ipo_row.stock_symbol)
        ticker = exchange_and_ticker.split(":")[-1].strip()
        first_trading_date = pd.NaT
        lookup_note = ""
        try:
            price_history = yfinance.Ticker(ticker).history(period="max", auto_adjust=False)
            if len(price_history):
                first_trading_date = pd.Timestamp(price_history.index.min()).tz_localize(None).normalize()
            else:
                lookup_note = "no price history"
        except Exception as error:  # delisted or unknown ticker
            lookup_note = f"error: {type(error).__name__}"
        recovered_rows.append(dict(object_id=ipo_row.object_id, stock_symbol=exchange_and_ticker, ticker=ticker,
                                   recovered_public_at=first_trading_date, note=lookup_note))
    recovered = pd.DataFrame(recovered_rows)
    print(f"IPO date recovery: {recovered.recovered_public_at.notna().sum()} / {len(recovered)} recovered")
    return recovered


def apply_recovered_ipo_dates(ipos: pd.DataFrame, recovered: Optional[pd.DataFrame]) -> pd.DataFrame:
    ipos = ipos.copy()
    ipos["public_at_source"] = np.where(ipos.public_at.notna(), "crunchbase", "missing")
    if recovered is None or len(recovered) == 0:
        return ipos
    recovered_dates = recovered.dropna(subset=["recovered_public_at"]).drop_duplicates("object_id")
    recovered_dates = recovered_dates.set_index("object_id").recovered_public_at
    fill_mask = ipos.public_at.isna() & ipos.object_id.isin(recovered_dates.index)
    ipos.loc[fill_mask, "public_at"] = pd.to_datetime(ipos.loc[fill_mask, "object_id"].map(recovered_dates)).values
    ipos.loc[fill_mask, "public_at_source"] = "yahoo_first_trade"
    return ipos


def _clean_funding_rounds(funding_rounds: pd.DataFrame) -> pd.DataFrame:
    rounds = funding_rounds.dropna(subset=["funded_at"])
    rounds = rounds[rounds.funding_round_code.isin(ROUND_CODE_TO_TOKEN)]          # drops post-IPO rounds
    rounds = rounds[(rounds.funded_at >= "1995-01-01") & (rounds.funded_at <= DATA_END_DATE)]
    amount_usd = rounds.raised_amount_usd.fillna(0)
    return pd.DataFrame({
        "company_id": rounds.object_id.values,
        "date": rounds.funded_at.values,
        "token": rounds.funding_round_code.map(ROUND_CODE_TO_TOKEN).values,
        "log_amount": np.where(amount_usd > 0, np.log10(amount_usd.clip(lower=1)), np.nan),
        "participants": rounds.participants.values,
        "funding_round_id": rounds.funding_round_id.values,
    })


def build_companies_and_events(raw_tables: Dict[str, pd.DataFrame], us_only: bool = True,
                               recovered_ipo_dates: Optional[pd.DataFrame] = None):
    """Returns (companies, events, preparation_log)."""
    log = {}
    funding_events = _clean_funding_rounds(raw_tables["funding_rounds"])
    companies = raw_tables["companies"]
    companies = companies[companies.index.isin(set(funding_events.company_id))].copy()
    log["funded_companies_all_countries"] = len(companies)
    if us_only:
        companies = companies[companies.country_code == "USA"].copy()
    log["funded_companies_used"] = len(companies)

    acquisitions = (raw_tables["acquisitions"].dropna(subset=["acquired_at"])
                    .sort_values("acquired_at").drop_duplicates("acquired_object_id")
                    .set_index("acquired_object_id"))
    ipos = apply_recovered_ipo_dates(raw_tables["ipos"], recovered_ipo_dates)
    ipos = ipos.sort_values("public_at").drop_duplicates("object_id").set_index("object_id")

    companies["terminal_token"] = None
    companies["terminal_date"] = pd.NaT
    companies["acquisition_price_usd"] = np.nan

    is_acquired = (companies.status == "acquired") & companies.index.isin(acquisitions.index)
    companies.loc[is_acquired, "terminal_token"] = "ACQ"
    companies.loc[is_acquired, "terminal_date"] = acquisitions.acquired_at.reindex(companies.index[is_acquired]).values
    companies.loc[is_acquired, "acquisition_price_usd"] = acquisitions.price_amount.reindex(companies.index[is_acquired]).values

    is_public = companies.status == "ipo"
    ipo_dates = ipos.public_at.reindex(companies.index[is_public])
    companies.loc[is_public, "terminal_token"] = "IPO"
    companies.loc[is_public, "terminal_date"] = ipo_dates.values
    log["ipo_total"] = int(is_public.sum())
    log["ipo_date_missing"] = int(ipo_dates.isna().sum())
    log["ipo_date_recovered"] = int((ipos.public_at_source.reindex(companies.index[is_public]) == "yahoo_first_trade").sum())

    is_closed = (companies.status == "closed") & companies.closed_at.notna()
    companies.loc[is_closed, "terminal_token"] = "CLOSE"
    companies.loc[is_closed, "terminal_date"] = companies.loc[is_closed, "closed_at"]

    # a terminal status without a usable date cannot be placed in time -> drop the company
    undated_terminal = companies.status.isin(["acquired", "ipo", "closed"]) & companies.terminal_date.isna()
    log["dropped_undated_terminal"] = int(undated_terminal.sum())
    companies = companies[~undated_terminal].copy()
    companies["terminal_date"] = pd.to_datetime(companies.terminal_date)

    funding_events = funding_events[funding_events.company_id.isin(companies.index)].copy()
    funding_events = funding_events.join(companies.terminal_date, on="company_id")
    funding_events = funding_events[funding_events.terminal_date.isna() |
                                    (funding_events.date <= funding_events.terminal_date)]
    funding_events = funding_events.drop(columns="terminal_date")
    funding_events["disclosed"] = np.nan

    terminal_companies = companies.dropna(subset=["terminal_token"])
    acquisition_price = terminal_companies.acquisition_price_usd.fillna(0)
    terminal_events = pd.DataFrame({
        "company_id": terminal_companies.index,
        "date": terminal_companies.terminal_date.values,
        "token": terminal_companies.terminal_token.values,
        "log_amount": np.where(acquisition_price > 0, np.log10(acquisition_price.clip(lower=1)), np.nan),
        "participants": np.nan,
        "funding_round_id": np.nan,
    })
    terminal_events["disclosed"] = np.where(terminal_events.token == "ACQ",
                                            terminal_events.log_amount.notna().astype(float), np.nan)

    events = pd.concat([funding_events, terminal_events], ignore_index=True)
    events["token_order"] = events.token.map({token: order for order, token in enumerate(EVENT_TOKENS)})
    events = events.sort_values(["company_id", "date", "token_order"]).drop(columns="token_order").reset_index(drop=True)

    companies["first_funding_date"] = funding_events.groupby("company_id").date.min().reindex(companies.index)
    companies["founded_year"] = companies.founded_at.dt.year
    companies.index.name = "company_id"

    log["events"] = len(events)
    log["token_counts"] = events.token.value_counts().to_dict()
    return companies, events, log


def build_big_exit_dates_all_companies(raw_tables: Dict[str, pd.DataFrame],
                                       recovered_ipo_dates: Optional[pd.DataFrame] = None) -> pd.Series:
    """Date of a big exit (IPO, or acquisition >= $100M) for every company in the database,
    any country. Used only to score investors' past track records."""
    ipos = apply_recovered_ipo_dates(raw_tables["ipos"], recovered_ipo_dates).dropna(subset=["public_at"])
    ipo_dates = ipos.groupby("object_id").public_at.min()
    acquisitions = raw_tables["acquisitions"].dropna(subset=["acquired_at"])
    big_acquisitions = acquisitions[acquisitions.price_amount.fillna(0) >= 10 ** BIG_EXIT_LOG10_USD]
    acquisition_dates = big_acquisitions.groupby("acquired_object_id").acquired_at.min()
    big_exit_dates = pd.concat([ipo_dates, acquisition_dates]).groupby(level=0).min()
    big_exit_dates.index.name = "company_id"
    return big_exit_dates.rename("big_exit_date")


def build_investor_participations(raw_tables: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per (investor, company, round date)."""
    round_dates = raw_tables["funding_rounds"][["funding_round_id", "funded_at"]].dropna()
    participations = raw_tables["investments"].merge(round_dates, on="funding_round_id", how="inner")
    return participations.rename(columns={"funded_object_id": "company_id",
                                          "investor_object_id": "investor_id",
                                          "funded_at": "round_date"})[["investor_id", "company_id", "round_date"]]


def exit_dates_from_events(events: pd.DataFrame) -> pd.DataFrame:
    """First exit date (IPO or acquisition) and big exit date of every company in our event table
    (VC-funded US companies). Used for founders' past track records. This set was chosen over
    'every company in the database' by 5-fold company-grouped cross-validation on the 2010
    training snapshots (AUPRC 0.129 vs 0.109 with a logistic model); the test set was not used."""
    exits = events[events.token.isin(["IPO", "ACQ"])]
    is_big = (exits.token == "IPO") | (exits.log_amount >= BIG_EXIT_LOG10_USD)
    exit_dates = pd.DataFrame({"any_exit_date": exits.groupby("company_id").date.min()})
    exit_dates["big_exit_date"] = exits[is_big].groupby("company_id").date.min().reindex(exit_dates.index)
    exit_dates.index.name = "company_id"
    return exit_dates


def build_people_links(raw_tables: Dict[str, pd.DataFrame]):
    """Returns (founder_links, person_company_links), each with columns person_id, company_id.
    Founders are people whose title at the company contains 'founder'."""
    relationships = raw_tables["relationships"]
    relationships = relationships[relationships.relationship_object_id.astype(str).str.startswith("c:")]
    links = relationships.rename(columns={"person_object_id": "person_id", "relationship_object_id": "company_id"})
    is_founder = links.title.str.lower().str.contains("founder", na=False)
    founder_links = links.loc[is_founder, ["person_id", "company_id"]].drop_duplicates()
    person_company_links = links[["person_id", "company_id"]].drop_duplicates()
    return founder_links, person_company_links
