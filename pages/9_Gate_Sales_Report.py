import io
import zipfile
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

try:
    from docx import Document
    from docx.shared import Inches, Pt, RGBColor
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    HAS_DOCX = True
except ImportError:
    HAS_DOCX = False


# ==============================================================================
# 1. DATA CLEANING & STANDARDIZATION FOR EARTH-RANGER GATE SALES EXPORT
# ==============================================================================
ITEM_NAME_NORMALIZATION = {
    "ROUND NECK T SHIRT": "ROUND NECK T-SHIRTS",
    "ROUND NECK T-SHIRT": "ROUND NECK T-SHIRTS",
    "ROUND NECK T SHIRTS": "ROUND NECK T-SHIRTS",
    "NEW POST CARDS": "NEW POST CARDS",
}


def clean_gate_sales_dataframe(
    df: pd.DataFrame,
    auto_fix_swapped_qty_amount: bool = True,
    merge_case_variants: bool = True,
) -> tuple[pd.DataFrame, list[str]]:
    """
    Cleans and standardizes EarthRanger Gate Sales (`triangle_gate_sales`) exports.
    Returns (cleaned_df, audit_notes).
    """
    work = df.copy()
    work.columns = [str(c).strip() for c in work.columns]
    audit_notes = []

    # Filter to gate sales events if mixed event export is uploaded
    if "Report_Type_Internal_Value" in work.columns:
        gate_sub = work[work["Report_Type_Internal_Value"].astype(str).str.strip() == "triangle_gate_sales"]
        if len(gate_sub) > 0:
            work = gate_sub.copy()

    # Locate key columns
    station_col = next((c for c in work.columns if c.lower() == "station"), None)
    item_col = next((c for c in work.columns if "item_sold" in c.lower() or c.lower() == "item"), None)
    qty_col = next((c for c in work.columns if "number_of_item" in c.lower() or "qty" in c.lower() or "quantity" in c.lower()), None)
    amt_ksh_col = next((c for c in work.columns if "amount_(ksh)" in c.lower() or "ksh" in c.lower()), None)
    amt_usd_col = next((c for c in work.columns if "amount_(usd)" in c.lower() or "usd" in c.lower()), None)
    pay_col = next((c for c in work.columns if "payment" in c.lower()), None)
    date_col = next((c for c in work.columns if "reported_at" in c.lower() or "date" in c.lower()), None)
    staff_col = next((c for c in work.columns if c == "Reported_by" or c.lower() == "reported_by"), None)

    if not station_col or not item_col or not amt_ksh_col:
        raise ValueError("Uploaded file must contain 'Station', 'Item_Sold_', and 'Amount_(Ksh)' columns.")

    work["Qty_Clean"] = pd.to_numeric(work[qty_col], errors="coerce") if qty_col else 1.0
    work["Amount_Ksh_Clean"] = pd.to_numeric(work[amt_ksh_col], errors="coerce")
    work["Amount_Usd_Clean"] = pd.to_numeric(work[amt_usd_col], errors="coerce").fillna(0.0) if amt_usd_col else 0.0

    # Detect and repair swapped Quantity vs Amount entries (e.g., Qty=3000, Amount=NaN)
    if auto_fix_swapped_qty_amount:
        swap_mask = work["Amount_Ksh_Clean"].isna() & (work["Qty_Clean"] >= 200)
        n_swapped = int(swap_mask.sum())
        if n_swapped > 0:
            for _, sr in work[swap_mask].iterrows():
                rid = sr.get("Report_Id", "N/A")
                itm = sr.get(item_col, "Unknown")
                val = sr["Qty_Clean"]
                audit_notes.append(
                    f"Repaired Record ID `{rid}` ({itm}): moved `{val:,.0f}` from Quantity to Amount (Ksh) and set Quantity = `1`."
                )
            work.loc[swap_mask, "Amount_Ksh_Clean"] = work.loc[swap_mask, "Qty_Clean"]
            work.loc[swap_mask, "Qty_Clean"] = 1.0

    work["Qty_Clean"] = work["Qty_Clean"].fillna(1).astype(int)
    work["Amount_Ksh_Clean"] = work["Amount_Ksh_Clean"].fillna(0.0)

    # Clean Station
    work["Station_Clean"] = work[station_col].fillna("Unspecified Station").astype(str).str.strip()

    # Clean Item Name
    def _clean_item(val):
        if pd.isna(val) or not str(val).strip():
            return "UNSPECIFIED ITEM"
        s = str(val).strip().replace("_", " ")
        s = " ".join(s.split())
        if merge_case_variants:
            s_up = s.upper()
            return ITEM_NAME_NORMALIZATION.get(s_up, s_up)
        return s

    work["Item_Clean"] = work[item_col].apply(_clean_item)
    n_unspec = int((work["Item_Clean"] == "UNSPECIFIED ITEM").sum())
    if n_unspec > 0:
        audit_notes.append(
            f"`{n_unspec}` transaction(s) had a blank item name and were grouped under `UNSPECIFIED ITEM`."
        )

    work["Payment_Clean"] = work[pay_col].fillna("Unspecified").astype(str).str.strip() if pay_col else "Unspecified"
    work["Staff_Clean"] = work[staff_col].fillna("Unspecified").astype(str).str.strip() if staff_col else "Unspecified"

    if date_col:
        work["Date_Clean"] = pd.to_datetime(work[date_col], errors="coerce")
    else:
        work["Date_Clean"] = pd.NaT

    return work.reset_index(drop=True), audit_notes


# ==============================================================================
# 2. REPORT TABLES & CHARTS (MATCHING MARA TRIANGLE MONTHLY REPORT STYLE)
# ==============================================================================
def build_sales_summaries(clean_df: pd.DataFrame):
    total_sales_ksh = float(clean_df["Amount_Ksh_Clean"].sum())
    total_items_sold = int(clean_df["Qty_Clean"].sum())
    total_txns = int(len(clean_df))

    # 1. Total Sales Per Station
    station_df = (
        clean_df.groupby("Station_Clean", as_index=False)
        .agg(
            Transactions=("Station_Clean", "count"),
            Number_Sold=("Qty_Clean", "sum"),
            Sum_KSH=("Amount_Ksh_Clean", "sum"),
        )
        .sort_values(by="Sum_KSH", ascending=False)
        .reset_index(drop=True)
    )
    station_df["Share (%)"] = (station_df["Sum_KSH"] / max(total_sales_ksh, 1.0) * 100.0).round(2)
    station_df = station_df.rename(columns={"Station_Clean": "Station", "Number_Sold": "Number Sold", "Sum_KSH": "Sum KSH"})

    # 2. Total Sales Per Item & Number Sold
    item_df = (
        clean_df.groupby("Item_Clean", as_index=False)
        .agg(
            Number_Sold=("Qty_Clean", "sum"),
            Sum_KSH=("Amount_Ksh_Clean", "sum"),
        )
        .sort_values(by=["Sum_KSH", "Number_Sold", "Item_Clean"], ascending=[False, False, True])
        .reset_index(drop=True)
    )
    item_df["Share (%)"] = (item_df["Sum_KSH"] / max(total_sales_ksh, 1.0) * 100.0).round(2)
    item_df = item_df.rename(columns={"Item_Clean": "Item", "Number_Sold": "Number Sold", "Sum_KSH": "Sum KSH"})

    # 3. Payment Method Breakdown
    payment_df = (
        clean_df.groupby("Payment_Clean", as_index=False)
        .agg(
            Transactions=("Payment_Clean", "count"),
            Number_Sold=("Qty_Clean", "sum"),
            Sum_KSH=("Amount_Ksh_Clean", "sum"),
        )
        .sort_values(by="Sum_KSH", ascending=False)
        .reset_index(drop=True)
    )
    payment_df["Share (%)"] = (payment_df["Sum_KSH"] / max(total_sales_ksh, 1.0) * 100.0).round(2)
    payment_df = payment_df.rename(columns={"Payment_Clean": "Payment Method", "Number_Sold": "Number Sold", "Sum_KSH": "Sum KSH"})

    return {
        "total_sales_ksh": total_sales_ksh,
        "total_items_sold": total_items_sold,
        "total_txns": total_txns,
        "station_df": station_df,
        "item_df": item_df,
        "payment_df": payment_df,
    }


def render_station_sales_chart(station_df: pd.DataFrame, report_period: str) -> bytes:
    """Renders Figure: Total Sales Per Station bar chart matching the Monthly Report."""
    fig, ax = plt.subplots(figsize=(8.2, 4.4), dpi=220)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    colors = ["#1F4E78", "#2E86C1", "#16A085", "#D4AC0D", "#8E44AD"]
    bars = ax.bar(
        station_df["Station"],
        station_df["Sum KSH"],
        color=[colors[i % len(colors)] for i in range(len(station_df))],
        width=0.48,
        edgecolor="#1B2631",
        linewidth=0.7,
        zorder=3,
    )

    max_val = float(station_df["Sum KSH"].max()) if len(station_df) > 0 else 1000.0
    ax.set_ylim(0, max_val * 1.22)
    ax.grid(axis="y", linestyle="--", alpha=0.45, zorder=1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for bar, (_, r) in zip(bars, station_df.iterrows()):
        val = float(r["Sum KSH"])
        qty = int(r["Number Sold"])
        pct = float(r["Share (%)"])
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + max_val * 0.025,
            f"Ksh {val:,.0f}\n({qty:,} items | {pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color="#1F4E78",
        )

    ax.set_title(
        f"{report_period.upper()} TOTAL SALES PER STATION",
        fontsize=11.5,
        fontweight="bold",
        color="#1F4E78",
        pad=12,
    )
    ax.set_ylabel("Total Sales (Ksh)", fontsize=9.8, fontweight="bold")
    ax.set_xlabel("Gate Station", fontsize=9.8, fontweight="bold")
    plt.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


def generate_gate_sales_word_report(
    report_period: str,
    prev_month_sales_ksh: float,
    summaries: dict,
    station_chart_png: bytes,
) -> bytes:
    """Generates a ready-to-insert Word (.docx) Gate Sales Summary matching the Monthly Report."""
    doc = Document()

    heading = doc.add_heading("Gate Sales Summary", level=1)
    heading.runs[0].font.color.rgb = RGBColor(0x1F, 0x4E, 0x78)

    tot_ksh = summaries["total_sales_ksh"]
    tot_items = summaries["total_items_sold"]
    station_df = summaries["station_df"]
    item_df = summaries["item_df"]

    p_intro = doc.add_paragraph()
    if prev_month_sales_ksh > 0:
        direction = "an increase" if tot_ksh >= prev_month_sales_ksh else "a decrease"
        p_intro.add_run(
            f"The total revenue collected from sales in {report_period} was KSH {tot_ksh:,.0f} "
            f"across {tot_items:,} items sold. This is {direction} from last month’s Ksh {prev_month_sales_ksh:,.0f}."
        )
    else:
        p_intro.add_run(
            f"The total revenue collected from sales in {report_period} was KSH {tot_ksh:,.0f} "
            f"across {tot_items:,} items sold."
        )

    # Total Sales Per Station Table + Chart
    h_st = doc.add_heading("Total Sales Per Station", level=2)
    h_st.runs[0].font.color.rgb = RGBColor(0x1F, 0x4E, 0x78)

    t_st = doc.add_table(rows=1, cols=4)
    t_st.style = "Table Grid"
    hdr_cells = t_st.rows[0].cells
    hdr_cells[0].text = "Station"
    hdr_cells[1].text = "Number Sold"
    hdr_cells[2].text = "Sum KSH"
    hdr_cells[3].text = "Share (%)"
    for cell in hdr_cells:
        for run in cell.paragraphs[0].runs:
            run.bold = True

    for _, r in station_df.iterrows():
        row_cells = t_st.add_row().cells
        row_cells[0].text = str(r["Station"])
        row_cells[1].text = f"{int(r['Number Sold']):,}"
        row_cells[2].text = f"{float(r['Sum KSH']):,.0f}"
        row_cells[3].text = f"{float(r['Share (%)']):.2f}%"

    tot_st_cells = t_st.add_row().cells
    tot_st_cells[0].text = "TOTAL"
    tot_st_cells[1].text = f"{tot_items:,}"
    tot_st_cells[2].text = f"{tot_ksh:,.0f}"
    tot_st_cells[3].text = "100.00%"
    for cell in tot_st_cells:
        for run in cell.paragraphs[0].runs:
            run.bold = True

    doc.add_paragraph()
    pic_p = doc.add_paragraph()
    pic_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pic_p.add_run().add_picture(io.BytesIO(station_chart_png), width=Inches(5.8))
    cap_p = doc.add_paragraph(f"Figure: {report_period} Total Sales Per Station")
    cap_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap_p.runs[0].italic = True

    # Total Sales Per Item Sold Table
    h_it = doc.add_heading("Total Sales Per Item Sold", level=2)
    h_it.runs[0].font.color.rgb = RGBColor(0x1F, 0x4E, 0x78)

    if len(item_df) > 0:
        top_item = item_df.iloc[0]
        p_top = doc.add_paragraph(
            f"{str(top_item['Item']).title()} generated the highest revenue on sales of "
            f"Ksh {float(top_item['Sum KSH']):,.0f} ({int(top_item['Number Sold']):,} units sold)."
        )

    t_it = doc.add_table(rows=1, cols=3)
    t_it.style = "Table Grid"
    ihdr = t_it.rows[0].cells
    ihdr[0].text = "Item"
    ihdr[1].text = "Number Sold"
    ihdr[2].text = "Sum KSH"
    for cell in ihdr:
        for run in cell.paragraphs[0].runs:
            run.bold = True

    for _, r in item_df.iterrows():
        rc = t_it.add_row().cells
        rc[0].text = str(r["Item"])
        rc[1].text = f"{int(r['Number Sold']):,}"
        rc[2].text = f"{float(r['Sum KSH']):,.0f}"

    it_tot_cells = t_it.add_row().cells
    it_tot_cells[0].text = "TOTAL"
    it_tot_cells[1].text = f"{tot_items:,}"
    it_tot_cells[2].text = f"{tot_ksh:,.0f}"
    for cell in it_tot_cells:
        for run in cell.paragraphs[0].runs:
            run.bold = True

    out_buf = io.BytesIO()
    doc.save(out_buf)
    out_buf.seek(0)
    return out_buf.getvalue()


# ==============================================================================
# 3. STREAMLIT PAGE UI
# ==============================================================================
st.title("🧾 Gate Sales Summary & Item Breakdown Report")
st.markdown(
    "Generates **Total Sales for the Month**, **Total Sales per Station**, and **Total Sales per Item & Number Sold** "
    "formatted to match the **Mara Triangle Mapping & Arrivals Report**."
)

sales_file = st.file_uploader(
    "Upload EarthRanger Gate Sales Export (`Event Export YYYY-MM-DD.csv` / `.xlsx`)",
    type=["csv", "xlsx", "xls"],
    key="gate_sales_file_uploader"
)

with st.sidebar:
    st.subheader("Report Settings")
    report_period = st.text_input("Report Month / Period", value="November 2026", key="gate_sales_period")
    prev_month_sales_ksh = st.number_input(
        "Previous Month Total Sales (Ksh — e.g., Oct 2026 = 830,050)",
        min_value=0.0,
        value=830050.0,
        step=500.0,
        key="gate_sales_prev_month"
    )
    auto_fix_swap = st.checkbox(
        "Auto-repair swapped Quantity/Amount entries (e.g., Qty=3000, Amount=NaN)",
        value=True,
        key="gate_sales_fix_swap"
    )
    merge_case_variants = st.checkbox(
        "Merge uppercase/underscore item duplicates (e.g., CAP + Cap)",
        value=True,
        key="gate_sales_merge_items"
    )

if sales_file is not None:
    if sales_file.name.lower().endswith((".xlsx", ".xls")):
        raw_df = pd.read_excel(sales_file)
    else:
        raw_df = pd.read_csv(sales_file)

    try:
        clean_df, audit_notes = clean_gate_sales_dataframe(
            raw_df,
            auto_fix_swapped_qty_amount=auto_fix_swap,
            merge_case_variants=merge_case_variants,
        )
    except ValueError as err:
        st.error(str(err))
        st.stop()

    # Optional Station Filter
    all_stations = sorted(clean_df["Station_Clean"].unique().tolist())
    selected_stations = st.multiselect(
        "Filter Stations:",
        options=all_stations,
        default=all_stations,
        key="gate_sales_station_filter"
    )
    if selected_stations:
        clean_df = clean_df[clean_df["Station_Clean"].isin(selected_stations)].reset_index(drop=True)

    if audit_notes:
        with st.expander(f"ℹ️ Data Quality & Cleaning Notes ({len(audit_notes)})", expanded=False):
            for note in audit_notes:
                st.markdown(f"- {note}")

    summaries = build_sales_summaries(clean_df)
    tot_ksh = summaries["total_sales_ksh"]
    tot_items = summaries["total_items_sold"]
    tot_txns = summaries["total_txns"]
    station_df = summaries["station_df"]
    item_df = summaries["item_df"]
    payment_df = summaries["payment_df"]

    # KPI Row
    k1, k2, k3, k4 = st.columns(4)
    delta_str = None
    if prev_month_sales_ksh > 0:
        diff = tot_ksh - prev_month_sales_ksh
        delta_str = f"{diff:+,.0f} Ksh vs prev month"
    k1.metric("Total Sales for the Month", f"Ksh {tot_ksh:,.0f}", delta=delta_str)
    k2.metric("Total Items Sold", f"{tot_items:,}")
    k3.metric("Total Transactions", f"{tot_txns:,}")
    if len(item_df) > 0:
        k4.metric(
            "Top Revenue Item",
            str(item_df.iloc[0]["Item"]),
            delta=f"Ksh {float(item_df.iloc[0]['Sum KSH']):,.0f} ({int(item_df.iloc[0]['Number Sold'])} sold)"
        )

    st.divider()

    # Executive Summary Narrative (Report Style)
    st.subheader("📝 Gate Sales Summary")
    if prev_month_sales_ksh > 0:
        comp_word = "an increase" if tot_ksh >= prev_month_sales_ksh else "a decrease"
        st.info(
            f"The total revenue collected from sales in **{report_period}** was **KSH {tot_ksh:,.0f}** "
            f"(**{tot_items:,}** items sold across **{tot_txns:,}** transactions). "
            f"This is {comp_word} from last month’s **Ksh {prev_month_sales_ksh:,.0f}**."
        )
    else:
        st.info(
            f"The total revenue collected from sales in **{report_period}** was **KSH {tot_ksh:,.0f}** "
            f"(**{tot_items:,}** items sold across **{tot_txns:,}** transactions)."
        )

    # 1. Total Sales Per Station Table + Chart
    st.subheader("🏛️ Total Sales Per Station")
    c_left, c_right = st.columns([1.05, 1.15])
    with c_left:
        st_display = station_df.copy()
        st_display["Sum KSH"] = st_display["Sum KSH"].map(lambda v: f"{v:,.0f}")
        st_display["Share (%)"] = st_display["Share (%)"].map(lambda v: f"{v:.2f}%")
        st.dataframe(st_display, use_container_width=True, hide_index=True)

        st.markdown("**Payment Method Breakdown**")
        pm_display = payment_df.copy()
        pm_display["Sum KSH"] = pm_display["Sum KSH"].map(lambda v: f"{v:,.0f}")
        pm_display["Share (%)"] = pm_display["Share (%)"].map(lambda v: f"{v:.2f}%")
        st.dataframe(pm_display, use_container_width=True, hide_index=True)

    station_chart_png = render_station_sales_chart(station_df, report_period=report_period)
    with c_right:
        st.image(station_chart_png, caption=f"{report_period} Total Sales Per Station", use_container_width=True)

    st.divider()

    # 2. Total Sales Per Item & Number Sold Table
    st.subheader("🛍️ Total Sales Per Item & Number Sold")
    if len(item_df) > 0:
        top_r = item_df.iloc[0]
        st.caption(
            f"**{top_r['Item']}** generated the highest revenue on sales of **Ksh {float(top_r['Sum KSH']):,.0f}** "
            f"(**{int(top_r['Number Sold']):,}** units sold)."
        )

    item_display = item_df[["Item", "Number Sold", "Sum KSH", "Share (%)"]].copy()
    item_display["Sum KSH"] = item_display["Sum KSH"].map(lambda v: f"{v:,.0f}")
    item_display["Share (%)"] = item_display["Share (%)"].map(lambda v: f"{v:.2f}%")
    st.dataframe(item_display, use_container_width=True, hide_index=True)

    # Downloads (.ZIP with Word Doc, CSVs, and Chart PNG)
    st.divider()
    safe_period = report_period.replace(" ", "_")
    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(f"Total_Sales_Per_Station_{safe_period}.csv", station_df.to_csv(index=False))
        zf.writestr(f"Total_Sales_Per_Item_{safe_period}.csv", item_df.to_csv(index=False))
        zf.writestr(f"Total_Sales_By_Payment_{safe_period}.csv", payment_df.to_csv(index=False))
        zf.writestr(f"Total_Sales_Per_Station_Chart_{safe_period}.png", station_chart_png)
        if HAS_DOCX:
            docx_bytes = generate_gate_sales_word_report(
                report_period=report_period,
                prev_month_sales_ksh=prev_month_sales_ksh,
                summaries=summaries,
                station_chart_png=station_chart_png,
            )
            zf.writestr(f"Gate_Sales_Summary_{safe_period}.docx", docx_bytes)
    zip_buf.seek(0)

    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            label="📦 Download Complete Gate Sales Package (.ZIP — Word + Tables + Chart)",
            data=zip_buf.getvalue(),
            file_name=f"Mara_Triangle_Gate_Sales_{safe_period}.zip",
            mime="application/zip",
            key="dl_gate_sales_zip"
        )
    if HAS_DOCX:
        with dl2:
            st.download_button(
                label="📄 Download Word Report Section (.DOCX)",
                data=docx_bytes,
                file_name=f"Gate_Sales_Summary_{safe_period}.docx",
                mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                key="dl_gate_sales_docx"
            )
else:
    st.info("👆 Upload your EarthRanger **Gate Sales Event Export (`.csv` or `.xlsx`)** above to generate the report.")
