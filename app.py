# app.py
# -*- coding: utf-8 -*-
"""
Streamlit 版：老後キャッシュフロー・シミュレーター（お手本）
- 住宅: 持ち家 / 賃貸（地域スカラー対応）
- 退職金・年金・生活費・イベント・物価・運用をGUIで設定
- 出力: 年次キャッシュフロー表、資産推移グラフ、CSVダウンロード

使い方：
$ pip install streamlit pandas numpy
$ streamlit run app.py
"""

from dataclasses import dataclass, field
from typing import List, Literal, Optional, Dict
import numpy as np
import pandas as pd
import streamlit as st

HousingType = Literal["own", "rent"]

# -----------------------------
# 地域家賃スカラー（必要に応じて編集）
# -----------------------------
REGION_SCALARS: Dict[str, float] = {
    "tokyo_23": 1.20,
    "yokohama_kawasaki": 1.10,
    "saitama_chiba": 1.00,
    "osaka_core": 1.08,
    "nagoya": 0.98,
    "fukuoka": 0.96,
    "regional_city": 0.90,
    "local": 0.85,
}

# -----------------------------
# モデル定義
# -----------------------------
@dataclass
class Renovation:
    year_offset: int
    amount_yen: int
    description: str = "renovation"

@dataclass
class OneOffEvent:
    year_offset: int
    amount_yen: int  # 支出は正、収入は負
    description: str = "one_off"

@dataclass
class HousingParams:
    kind: HousingType
    # 賃貸用
    region_key: Optional[str] = None
    region_rent_scalar: float = 1.0
    base_rent_monthly_yen: int = 0
    lease_renewal_cycle_years: Optional[int] = 2
    lease_renewal_fee_months: float = 0.5
    # 持ち家用
    property_tax_annual_yen: int = 0
    home_insurance_annual_yen: int = 0
    maintenance_rate_on_home_value: float = 0.012
    initial_home_value_yen: int = 0
    home_depreciation_rate: float = 0.015
    renovations: List[Renovation] = field(default_factory=list)

@dataclass
class IncomeParams:
    pension_monthly_yen: int
    other_income_annual_yen: int = 0
    retirement_lump_sum_yen: int = 0
    retirement_lump_sum_tax_rate: float = 0.0

@dataclass
class SpendingParams:
    base_living_cost_monthly_yen: int
    healthcare_annual_yen: int = 0
    longterm_care_annual_yen: int = 0
    one_off_events: List[OneOffEvent] = field(default_factory=list)

@dataclass
class MacroParams:
    inflation_rate: float
    rent_inflation_bias: float = 0.0
    return_rate: float = 0.02
    return_tax_rate: float = 0.2

@dataclass
class SimulationConfig:
    years: int
    start_age_main: int = 65
    initial_fin_assets_yen: int = 0
    safe_failure_when_negative: bool = False

# -----------------------------
# ユーティリティ
# -----------------------------

def after_tax_return(gross_rate: float, tax_rate: float) -> float:
    return gross_rate * (1 - tax_rate)

# -----------------------------
# シミュレーション本体
# -----------------------------

def simulate_retirement(
    sim: SimulationConfig,
    housing: HousingParams,
    income: IncomeParams,
    spending: SpendingParams,
    macro: MacroParams,
) -> pd.DataFrame:
    eff_return = after_tax_return(macro.return_rate, macro.return_tax_rate)

    # 初期資産（退職金税引後を加算）
    retirement_net = int(round(income.retirement_lump_sum_yen * (1 - income.retirement_lump_sum_tax_rate)))
    assets = sim.initial_fin_assets_yen + retirement_net

    # 賃貸の初期家賃
    if housing.kind == "rent":
        scalar = housing.region_rent_scalar
        if housing.region_key and housing.region_key in REGION_SCALARS:
            scalar = REGION_SCALARS[housing.region_key]
        rent0 = housing.base_rent_monthly_yen * scalar
    else:
        rent0 = 0.0

    rows = []
    home_value = float(housing.initial_home_value_yen)

    for y in range(sim.years):
        age = sim.start_age_main + y

        # 物価スライド
        infl_mult = (1 + macro.inflation_rate) ** y
        rent_mult = (1 + (macro.inflation_rate + (macro.rent_inflation_bias if housing.kind == "rent" else 0.0))) ** y

        # 収入
        pension_annual = income.pension_monthly_yen * 12 * infl_mult
        other_income = income.other_income_annual_yen * infl_mult
        gross_income = pension_annual + other_income

        # 住居支出
        if housing.kind == "rent":
            rent_annual = rent0 * 12 * rent_mult
            renewal_fee = 0.0
            if housing.lease_renewal_cycle_years and housing.lease_renewal_fee_months and housing.lease_renewal_cycle_years > 0:
                if y > 0 and (y % housing.lease_renewal_cycle_years == 0):
                    renewal_fee = (rent0 * rent_mult) * housing.lease_renewal_fee_months
        else:
            rent_annual = 0.0
            renewal_fee = 0.0

        if housing.kind == "own":
            property_tax = housing.property_tax_annual_yen * infl_mult
            insurance = housing.home_insurance_annual_yen * infl_mult
            maintenance = (home_value * housing.maintenance_rate_on_home_value) * infl_mult
            home_value *= (1 - housing.home_depreciation_rate)
        else:
            property_tax = insurance = maintenance = 0.0

        # その他支出
        base_living = spending.base_living_cost_monthly_yen * 12 * infl_mult
        healthcare = spending.healthcare_annual_yen * infl_mult
        longterm = spending.longterm_care_annual_yen * infl_mult

        # イベント
        events_cost = 0.0
        if housing.kind == "own":
            for rv in housing.renovations:
                if rv.year_offset == y:
                    events_cost += rv.amount_yen * infl_mult
        for ev in spending.one_off_events:
            if ev.year_offset == y:
                events_cost += ev.amount_yen * infl_mult

        total_spending = (
            rent_annual + renewal_fee +
            property_tax + insurance + maintenance +
            base_living + healthcare + longterm +
            events_cost
        )

        net_cash_flow = gross_income - total_spending
        assets = (assets + net_cash_flow) * (1 + eff_return)

        broke = assets < 0 and sim.safe_failure_when_negative

        rows.append({
            "year": y,
            "age": age,
            "income_total": round(gross_income),
            "pension_annual": round(pension_annual),
            "other_income": round(other_income),
            "spend_total": round(total_spending),
            "spend_housing_rent": round(rent_annual + renewal_fee),
            "spend_property_tax_ins_maint": round(property_tax + insurance + maintenance),
            "spend_base_living": round(base_living),
            "spend_healthcare": round(healthcare),
            "spend_longtermcare": round(longterm),
            "spend_events": round(events_cost),
            "net_cash_flow": round(net_cash_flow),
            "assets_end": round(assets),
            "home_value_est": round(home_value),
            "broke": broke,
        })

        if broke:
            break

    return pd.DataFrame(rows)

# -----------------------------
# Streamlit UI
# -----------------------------

def main():
    st.set_page_config(page_title="老後キャッシュフロー・シミュレーター", layout="wide")
    st.title("老後キャッシュフロー・シミュレーター（お手本）")
    st.caption("住宅・退職金・年金・物価・運用等の条件を設定して、年次キャッシュフローを試算します。")

    with st.sidebar:
        st.header("基本設定")
        years = st.number_input("シミュレーション年数", min_value=1, max_value=60, value=35, step=1)
        start_age = st.number_input("開始年齢（主たる人）", min_value=40, max_value=90, value=65, step=1)
        init_assets = st.number_input("初期の金融資産（円）", min_value=0, max_value=500_000_000, value=8_000_000, step=100_000, format="%d")

        st.header("住宅条件")
        house_kind = st.selectbox("住居形態", options=["rent", "own"], format_func=lambda x: "賃貸" if x=="rent" else "持ち家")

        if house_kind == "rent":
            region_key = st.selectbox("地域スカラー", options=list(REGION_SCALARS.keys()), index=2)
            base_rent = st.number_input("基準家賃（円/月）", min_value=0, max_value=1_000_000, value=120_000, step=5_000, format="%d")
            lease_cycle = st.number_input("更新周期（年）", min_value=0, max_value=10, value=2, step=1)
            lease_fee_mo = st.number_input("更新料（月数）", min_value=0.0, max_value=3.0, value=0.5, step=0.1)
        else:
            region_key = None
            base_rent = 0
            lease_cycle = 0
            lease_fee_mo = 0.0

        if house_kind == "own":
            prop_tax = st.number_input("固定資産税（円/年）", min_value=0, max_value=2_000_000, value=120_000, step=10_000, format="%d")
            home_ins = st.number_input("火災・地震保険（円/年）", min_value=0, max_value=1_000_000, value=30_000, step=5_000, format="%d")
            maint_rate = st.number_input("維持管理費率（家屋価値×年率）", min_value=0.0, max_value=0.05, value=0.012, step=0.001)
            home_value0 = st.number_input("家屋価値の初期値（円）", min_value=0, max_value=300_000_000, value=30_000_000, step=500_000, format="%d")
            depr = st.number_input("劣化率（年率・参考）", min_value=0.0, max_value=0.10, value=0.015, step=0.001)
            st.markdown("**リフォーム予定**（例：10年目に250万円、20年目に300万円）")
            rv10 = st.number_input("10年目（円）", min_value=0, max_value=10_000_000, value=2_500_000, step=100_000, format="%d")
            rv20 = st.number_input("20年目（円）", min_value=0, max_value=10_000_000, value=3_000_000, step=100_000, format="%d")
        else:
            prop_tax = home_ins = 0
            maint_rate = 0.0
            home_value0 = 0
            depr = 0.0
            rv10 = rv20 = 0

        st.header("収入条件")
        pension = st.number_input("年金（月額・円）", min_value=0, max_value=1_000_000, value=220_000, step=5_000, format="%d")
        other_inc = st.number_input("その他収入（年額・円）", min_value=0, max_value=10_000_000, value=0, step=50_000, format="%d")
        retire_ls = st.number_input("退職金（円）", min_value=0, max_value=100_000_000, value=16_000_000, step=100_000, format="%d")
        retire_tax = st.number_input("退職金の実効税率（概算）", min_value=0.0, max_value=0.5, value=0.03, step=0.01)

        st.header("支出条件（住居費除く）")
        base_living = st.number_input("生活費ベース（月額・円）", min_value=0, max_value=1_000_000, value=230_000, step=5_000, format="%d")
        health = st.number_input("医療費（年額・円）", min_value=0, max_value=5_000_000, value=120_000, step=10_000, format="%d")
        care = st.number_input("介護費（年額・円）", min_value=0, max_value=5_000_000, value=0, step=10_000, format="%d")
        st.markdown("**一時イベント**（旅行・車買替など。支出は正、収入は負）")
        ev5 = st.number_input("5年目（円）", min_value=-10_000_000, max_value=10_000_000, value=800_000, step=50_000, format="%d")
        ev15 = st.number_input("15年目（円）", min_value=-10_000_000, max_value=10_000_000, value=1_500_000, step=50_000, format="%d")

        st.header("マクロ条件")
        infl = st.number_input("物価上昇率（年率）", min_value=-0.05, max_value=0.10, value=0.02, step=0.005)
        rent_bias = st.number_input("家賃上振れ（年率）", min_value=-0.05, max_value=0.10, value=0.00, step=0.005)
        ret = st.number_input("運用利回り（年率・税引前）", min_value=-0.10, max_value=0.15, value=0.025, step=0.005)
        ret_tax = st.number_input("運用益課税率", min_value=0.0, max_value=0.5, value=0.20, step=0.01)

        run_btn = st.button("シミュレーション実行", use_container_width=True)

    # パラメータの束ね
    housing = HousingParams(
        kind=house_kind,
        region_key=region_key,
        base_rent_monthly_yen=int(base_rent),
        lease_renewal_cycle_years=int(lease_cycle) if lease_cycle > 0 else None,
        lease_renewal_fee_months=float(lease_fee_mo),
        property_tax_annual_yen=int(prop_tax),
        home_insurance_annual_yen=int(home_ins),
        maintenance_rate_on_home_value=float(maint_rate),
        initial_home_value_yen=int(home_value0),
        home_depreciation_rate=float(depr),
        renovations=[
            Renovation(year_offset=10, amount_yen=int(rv10), description="renovation_10y") if rv10 else None,
            Renovation(year_offset=20, amount_yen=int(rv20), description="renovation_20y") if rv20 else None,
        ]
    )
    housing.renovations = [rv for rv in housing.renovations if rv is not None]

    income = IncomeParams(
        pension_monthly_yen=int(pension),
        other_income_annual_yen=int(other_inc),
        retirement_lump_sum_yen=int(retire_ls),
        retirement_lump_sum_tax_rate=float(retire_tax),
    )

    spending = SpendingParams(
        base_living_cost_monthly_yen=int(base_living),
        healthcare_annual_yen=int(health),
        longterm_care_annual_yen=int(care),
        one_off_events=[
            OneOffEvent(year_offset=5, amount_yen=int(ev5), description="event_5y") if ev5 else None,
            OneOffEvent(year_offset=15, amount_yen=int(ev15), description="event_15y") if ev15 else None,
        ]
    )
    spending.one_off_events = [ev for ev in spending.one_off_events if ev is not None]

    macro = MacroParams(
        inflation_rate=float(infl),
        rent_inflation_bias=float(rent_bias),
        return_rate=float(ret),
        return_tax_rate=float(ret_tax),
    )

    sim = SimulationConfig(
        years=int(years),
        start_age_main=int(start_age),
        initial_fin_assets_yen=int(init_assets),
        safe_failure_when_negative=False,
    )

    # 実行と出力
    if run_btn:
        df = simulate_retirement(sim, housing, income, spending, macro)

        # KPI
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.metric("最終年齢", int(df["age"].iloc[-1]))
        with c2:
            st.metric("最終資産残高", f"{int(df['assets_end'].iloc[-1]):,} 円")
        with c3:
            st.metric("最小資産残高", f"{int(df['assets_end'].min()):,} 円")
        with c4:
            st.metric("破綻フラグ有無", "あり" if df["broke"].any() else "なし")

        st.subheader("資産残高の推移")
        st.line_chart(df.set_index("age")["assets_end"])

        st.subheader("年次キャッシュフロー表")
        st.dataframe(df, use_container_width=True)

        # CSV ダウンロード
        csv = df.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            label="CSVをダウンロード",
            data=csv,
            file_name="retirement_simulation.csv",
            mime="text/csv",
            use_container_width=True,
        )

        with st.expander("前提の要約", expanded=False):
            st.write({
                "housing": housing.__dict__,
                "income": income.__dict__,
                "spending": {
                    **{k: v for k, v in spending.__dict__.items() if k != "one_off_events"},
                    "one_off_events": [e.__dict__ for e in spending.one_off_events],
                },
                "macro": macro.__dict__,
                "sim": sim.__dict__,
            })

if __name__ == "__main__":
    main()
