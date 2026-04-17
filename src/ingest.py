from __future__ import annotations

import json
from dataclasses import dataclass
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RawPaths:
    products: Path
    sales: Path
    inventory: Path
    promotions: Path


def load_params(path: str) -> dict:
    with Path(path).open("r", encoding="utf-8") as handle:
        params = yaml.safe_load(handle)
    logger.info("loaded params from %s", path)
    return params


def ensure_directories(paths) -> None:
    for path in paths:
        Path(path).mkdir(parents=True, exist_ok=True)


def ensure_dataset(params: dict) -> RawPaths:
    ensure_directories(params["paths"].values())
    raw_dir = Path(params["paths"]["raw_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_paths = RawPaths(
        products=raw_dir / "products.csv",
        sales=raw_dir / "sales.csv",
        inventory=raw_dir / "inventory.csv",
        promotions=raw_dir / "promotions.csv",
    )
    metadata_path = raw_dir / "_dataset_metadata.json"

    if dataset_is_current(raw_paths, metadata_path, params["dataset_version"]):
        logger.info("using cached dataset | version=%s dir=%s", params["dataset_version"], raw_dir)
        return raw_paths

    logger.info("preparing dataset | version=%s dir=%s", params["dataset_version"], raw_dir)
    prepare_kaggle_dataset(raw_paths, metadata_path, params)
    return raw_paths


def dataset_is_current(raw_paths: RawPaths, metadata_path: Path, dataset_version: str) -> bool:
    if not all(path.exists() for path in raw_paths.__dict__.values()):
        return False
    if not metadata_path.exists():
        return False
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    is_current = metadata.get("dataset_version") == dataset_version
    if not is_current:
        logger.info(
            "dataset refresh required | current_version=%s requested_version=%s",
            metadata.get("dataset_version"),
            dataset_version,
        )
    return is_current


def prepare_kaggle_dataset(paths: RawPaths, metadata_path: Path, params: dict) -> None:
    dataset_cfg = params["dataset"]
    source_dir = Path(dataset_cfg["source_extract_dir"])
    resolved_source_dir = source_dir if source_dir.is_absolute() else paths.products.parent / source_dir

    source_tables = load_kaggle_source_tables(resolved_source_dir)
    raw_tables = transform_kaggle_retail_to_raw_tables(source_tables, params)

    raw_tables["products"].to_csv(paths.products, index=False)
    raw_tables["sales"].to_csv(paths.sales, index=False)
    raw_tables["inventory"].to_csv(paths.inventory, index=False)
    raw_tables["promotions"].to_csv(paths.promotions, index=False)

    metadata = {
        "dataset_version": params["dataset_version"],
        "source": dataset_cfg["source"],
        "kaggle_dataset": dataset_cfg["kaggle_dataset"],
        "source_extract_dir": str(resolved_source_dir),
        "product_limit": int(dataset_cfg.get("product_limit", 150)),
        "min_history_months": int(params["training"].get("min_history_months", 6)),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    logger.info(
        "prepared Kaggle dataset | source_dir=%s products=%s sales=%s inventory=%s promotions=%s",
        resolved_source_dir,
        len(raw_tables["products"]),
        len(raw_tables["sales"]),
        len(raw_tables["inventory"]),
        len(raw_tables["promotions"]),
    )


def load_kaggle_source_tables(source_dir: Path) -> dict[str, pd.DataFrame]:
    file_map = {
        "stores": "store_master.csv",
        "products": "sku_master.csv",
        "sales": "sales_transactions.csv",
        "inventory": "inventory_snapshot.csv",
        "promotions": "promotions.csv",
    }
    missing = [filename for filename in file_map.values() if not (source_dir / filename).exists()]
    if missing:
        missing_text = ", ".join(missing)
        raise FileNotFoundError(
            "Kaggle source files are missing. Expected them under "
            f"{source_dir}. Missing: {missing_text}. Download and extract the Kaggle dataset first."
        )

    tables = {
        "stores": pd.read_csv(source_dir / file_map["stores"]),
        "products": pd.read_csv(source_dir / file_map["products"]),
        "sales": pd.read_csv(source_dir / file_map["sales"]),
        "inventory": pd.read_csv(source_dir / file_map["inventory"]),
        "promotions": pd.read_csv(source_dir / file_map["promotions"]),
    }
    logger.info("loaded Kaggle source tables from %s", source_dir)
    return tables


def transform_kaggle_retail_to_raw_tables(source_tables: dict[str, pd.DataFrame], params: dict) -> dict[str, pd.DataFrame]:
    dataset_cfg = params["dataset"]
    product_limit = int(dataset_cfg.get("product_limit", 150))
    min_history_months = int(params["training"].get("min_history_months", 6))

    sales = clean_kaggle_sales(source_tables["sales"])
    products = clean_kaggle_products(source_tables["products"])
    inventory_snapshot = clean_kaggle_inventory(source_tables["inventory"])
    promotions = clean_kaggle_promotions(source_tables["promotions"])

    sales = sales.merge(products[["product_id", "product_name", "category"]], on="product_id", how="inner")
    monthly_sales = build_monthly_sales_frame(sales)

    ranked_products = (
        monthly_sales.groupby("product_id", as_index=False)
        .agg(active_months=("month_start", "nunique"), total_units=("monthly_sales", "sum"))
        .query("active_months >= @min_history_months")
        .sort_values(["active_months", "total_units"], ascending=[False, False])
    )
    selected_product_ids = ranked_products["product_id"] if product_limit <= 0 else ranked_products["product_id"].head(product_limit)
    if selected_product_ids.empty:
        raise ValueError("No Kaggle products met the minimum history requirement.")

    sales = sales[sales["product_id"].isin(selected_product_ids)].copy()
    monthly_sales = monthly_sales[monthly_sales["product_id"].isin(selected_product_ids)].copy()
    products = build_products_table(products[products["product_id"].isin(selected_product_ids)].copy(), monthly_sales)
    inventory = build_inventory_table(monthly_sales, inventory_snapshot)
    monthly_promotions = build_promotions_table(sales, promotions, products)

    daily_sales = (
        sales.groupby(["date", "product_id"], as_index=False)
        .agg(quantity=("quantity", "sum"), sales_value=("sales_value", "sum"))
    )
    daily_sales["unit_price"] = daily_sales["sales_value"] / daily_sales["quantity"]
    daily_sales = daily_sales[["date", "product_id", "quantity", "unit_price"]].sort_values(["product_id", "date"]).reset_index(drop=True)

    raw_tables = {
        "products": products,
        "sales": daily_sales,
        "inventory": inventory,
        "promotions": monthly_promotions,
    }
    logger.info(
        "transformed source tables | selected_products=%s training_months=%s sales_rows=%s",
        len(products),
        monthly_sales["month_start"].nunique(),
        len(daily_sales),
    )
    return raw_tables


def clean_kaggle_sales(source_frame: pd.DataFrame) -> pd.DataFrame:
    sales = source_frame.rename(
        columns={
            "transaction_id": "transaction_id",
            "store_id": "store_id",
            "sku_id": "product_id",
            "product_id": "product_id",
            "date": "date",
            "transaction_date": "date",
            "quantity": "quantity",
            "qty": "quantity",
            "unit_price": "unit_price",
            "price": "unit_price",
            "discount": "discount_amount",
            "discount_amount": "discount_amount",
            "promo_id": "promo_id",
            "promotion_id": "promo_id",
        }
    ).copy()
    required = {"product_id", "date", "quantity", "unit_price"}
    missing = required.difference(sales.columns)
    if missing:
        raise ValueError(f"Kaggle sales_transactions.csv is missing columns: {sorted(missing)}")

    sales["date"] = pd.to_datetime(sales["date"], errors="coerce")
    sales["quantity"] = pd.to_numeric(sales["quantity"], errors="coerce")
    sales["unit_price"] = pd.to_numeric(sales["unit_price"], errors="coerce")
    discount_series = sales["discount_amount"] if "discount_amount" in sales.columns else pd.Series(0.0, index=sales.index)
    promo_series = sales["promo_id"] if "promo_id" in sales.columns else pd.Series("", index=sales.index, dtype="string")
    sales["discount_amount"] = pd.to_numeric(discount_series, errors="coerce").fillna(0.0)
    sales["promo_id"] = promo_series.astype("string").fillna("")
    sales["product_id"] = sales["product_id"].astype(str).str.strip()

    sales = sales[sales["date"].notna() & sales["quantity"].gt(0) & sales["unit_price"].gt(0)].copy()
    sales["date"] = sales["date"].dt.normalize()
    sales["sales_value"] = (sales["unit_price"] * sales["quantity"]) - sales["discount_amount"]
    sales["sales_value"] = sales["sales_value"].clip(lower=0.0)
    return sales.reset_index(drop=True)


def clean_kaggle_products(source_frame: pd.DataFrame) -> pd.DataFrame:
    products = source_frame.rename(
        columns={
            "sku_id": "product_id",
            "product_id": "product_id",
            "sku_name": "product_name",
            "product_name": "product_name",
            "category": "category",
            "department": "category",
            "base_price": "base_price",
            "list_price": "base_price",
        }
    ).copy()
    required = {"product_id", "product_name"}
    missing = required.difference(products.columns)
    if missing:
        raise ValueError(f"Kaggle sku_master.csv is missing columns: {sorted(missing)}")

    products["product_id"] = products["product_id"].astype(str).str.strip()
    products["product_name"] = products["product_name"].astype("string").fillna("").str.strip()
    category_series = products["category"] if "category" in products.columns else pd.Series("General Merchandise", index=products.index)
    base_price_series = products["base_price"] if "base_price" in products.columns else pd.Series(np.nan, index=products.index)
    products["category"] = category_series.astype("string").fillna("General Merchandise").str.strip()
    products["base_price"] = pd.to_numeric(base_price_series, errors="coerce")
    return products[products["product_name"].ne("")].drop_duplicates("product_id").reset_index(drop=True)


def clean_kaggle_inventory(source_frame: pd.DataFrame) -> pd.DataFrame:
    inventory = source_frame.rename(
        columns={
            "sku_id": "product_id",
            "product_id": "product_id",
            "stock_on_hand": "stock_on_hand",
            "inventory_units": "stock_on_hand",
            "reorder_point": "reorder_point",
            "safety_stock": "safety_stock",
        }
    ).copy()
    required = {"product_id", "stock_on_hand"}
    missing = required.difference(inventory.columns)
    if missing:
        raise ValueError(f"Kaggle inventory_snapshot.csv is missing columns: {sorted(missing)}")

    inventory["product_id"] = inventory["product_id"].astype(str).str.strip()
    inventory["stock_on_hand"] = pd.to_numeric(inventory["stock_on_hand"], errors="coerce").fillna(0.0)
    reorder_series = inventory["reorder_point"] if "reorder_point" in inventory.columns else pd.Series(0.0, index=inventory.index)
    safety_series = inventory["safety_stock"] if "safety_stock" in inventory.columns else pd.Series(0.0, index=inventory.index)
    inventory["reorder_point"] = pd.to_numeric(reorder_series, errors="coerce").fillna(0.0)
    inventory["safety_stock"] = pd.to_numeric(safety_series, errors="coerce").fillna(0.0)
    return inventory.reset_index(drop=True)


def clean_kaggle_promotions(source_frame: pd.DataFrame) -> pd.DataFrame:
    promotions = source_frame.rename(
        columns={
            "promo_id": "promo_id",
            "promotion_id": "promo_id",
            "start_date": "start_date",
            "end_date": "end_date",
            "discount_pct": "discount_pct",
            "discount_percent": "discount_pct",
            "target_type": "target_type",
            "target_value": "target_value",
        }
    ).copy()
    required = {"promo_id", "start_date", "end_date"}
    missing = required.difference(promotions.columns)
    if missing:
        raise ValueError(f"Kaggle promotions.csv is missing columns: {sorted(missing)}")

    promotions["promo_id"] = promotions["promo_id"].astype("string").fillna("").str.strip()
    promotions["start_date"] = pd.to_datetime(promotions["start_date"], errors="coerce")
    promotions["end_date"] = pd.to_datetime(promotions["end_date"], errors="coerce")
    discount_series = promotions["discount_pct"] if "discount_pct" in promotions.columns else pd.Series(0.0, index=promotions.index)
    target_type_series = promotions["target_type"] if "target_type" in promotions.columns else pd.Series("", index=promotions.index, dtype="string")
    target_value_series = promotions["target_value"] if "target_value" in promotions.columns else pd.Series("", index=promotions.index, dtype="string")
    promotions["discount_pct"] = pd.to_numeric(discount_series, errors="coerce").fillna(0.0)
    promotions["target_type"] = target_type_series.astype("string").fillna("").str.strip().str.lower()
    promotions["target_value"] = target_value_series.astype("string").fillna("").str.strip()
    return promotions[promotions["promo_id"].ne("") & promotions["start_date"].notna() & promotions["end_date"].notna()].reset_index(drop=True)


def build_monthly_sales_frame(sales: pd.DataFrame) -> pd.DataFrame:
    monthly = (
        sales.assign(month_start=sales["date"].dt.to_period("M").dt.to_timestamp())
        .groupby(["product_id", "month_start"], as_index=False)
        .agg(
            monthly_sales=("quantity", "sum"),
            average_price=("unit_price", "mean"),
            sales_value=("sales_value", "sum"),
            active_days=("date", lambda values: values.nunique()),
        )
        .sort_values(["product_id", "month_start"])
        .reset_index(drop=True)
    )
    return monthly


def build_products_table(products: pd.DataFrame, monthly_sales: pd.DataFrame) -> pd.DataFrame:
    stats = []
    for product_id, group in monthly_sales.groupby("product_id"):
        ordered = group.sort_values("month_start").reset_index(drop=True)
        series = ordered["monthly_sales"].astype(float)
        overall_mean = float(series.mean()) if not series.empty else 0.0
        monthly_profile = ordered.assign(month_number=ordered["month_start"].dt.month).groupby("month_number")["monthly_sales"].mean()

        if overall_mean > 0:
            seasonality_strength = float((monthly_profile - overall_mean).abs().mean() / overall_mean)
        else:
            seasonality_strength = 0.0

        if len(ordered) > 1 and overall_mean > 0:
            slope, _ = np.polyfit(np.arange(len(ordered), dtype=float), series.to_numpy(dtype=float), 1)
            trend_strength = float(slope / overall_mean)
        else:
            trend_strength = 0.0

        stats.append(
            {
                "product_id": product_id,
                "base_price": round(float(ordered["average_price"].median()), 2),
                "seasonality_strength": round(float(np.clip(seasonality_strength, 0.0, 1.0)), 3),
                "trend_strength": round(float(np.clip(trend_strength, -1.0, 1.0)), 4),
            }
        )

    stats_frame = pd.DataFrame(stats)
    products = products.merge(stats_frame, on="product_id", how="inner", suffixes=("", "_derived"))
    products["base_price"] = products["base_price_derived"].fillna(products["base_price"]).fillna(0.0).round(2)
    products["seasonality_strength"] = products["seasonality_strength"].fillna(0.0)
    products["trend_strength"] = products["trend_strength"].fillna(0.0)
    products["category"] = products["category"].replace("", "General Merchandise").fillna("General Merchandise")
    return products[
        ["product_id", "product_name", "category", "base_price", "seasonality_strength", "trend_strength"]
    ].sort_values("product_id").reset_index(drop=True)


def build_inventory_table(monthly_sales: pd.DataFrame, inventory_snapshot: pd.DataFrame) -> pd.DataFrame:
    inventory_base = (
        inventory_snapshot.groupby("product_id", as_index=False)
        .agg(
            stock_on_hand=("stock_on_hand", "sum"),
            reorder_point=("reorder_point", "sum"),
            safety_stock=("safety_stock", "sum"),
        )
    )
    inventory = monthly_sales.merge(inventory_base, on="product_id", how="left")
    prior_mean = (
        inventory.groupby("product_id")["monthly_sales"]
        .shift(1)
        .rolling(3, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
    )
    demand_proxy = prior_mean.fillna(inventory.groupby("product_id")["monthly_sales"].shift(1)).fillna(inventory["monthly_sales"])
    static_buffer = inventory["stock_on_hand"].fillna(0.0) + inventory["safety_stock"].fillna(0.0) + inventory["reorder_point"].fillna(0.0)
    inventory["inventory_units"] = np.ceil(np.maximum(static_buffer, demand_proxy * 1.25)).astype(int)
    return inventory[["product_id", "month_start", "inventory_units"]].sort_values(["product_id", "month_start"]).reset_index(drop=True)


def build_promotions_table(sales: pd.DataFrame, promotions: pd.DataFrame, products: pd.DataFrame) -> pd.DataFrame:
    promo_map = promotions.rename(columns={"promo_id": "promo_id"}).copy()
    sales_with_promos = sales.copy()
    sales_with_promos["month_start"] = sales_with_promos["date"].dt.to_period("M").dt.to_timestamp()

    promo_sales = sales_with_promos[sales_with_promos["promo_id"].ne("")].merge(promo_map, on="promo_id", how="left")
    promo_sales["promo_discount"] = promo_sales["discount_pct"].fillna(0.0) / 100.0

    targeted_product_promos = promo_map[
        promo_map["target_type"].isin(["sku", "product", "item"]) & promo_map["target_value"].ne("")
    ].copy()
    targeted_product_promos = targeted_product_promos.rename(columns={"target_value": "product_id"})
    targeted_product_promos["product_id"] = targeted_product_promos["product_id"].astype(str).str.strip()

    targeted_category_promos = promo_map[promo_map["target_type"].isin(["category", "department"]) & promo_map["target_value"].ne("")].copy()
    targeted_category_promos["target_value"] = targeted_category_promos["target_value"].astype(str).str.strip()
    category_matches = targeted_category_promos.merge(
        products[["product_id", "category"]],
        left_on="target_value",
        right_on="category",
        how="inner",
    )

    expanded = pd.concat(
        [
            targeted_product_promos[["promo_id", "product_id", "start_date", "end_date", "discount_pct"]],
            category_matches[["promo_id", "product_id", "start_date", "end_date", "discount_pct"]],
        ],
        ignore_index=True,
    ).drop_duplicates()

    expanded["month_start"] = expanded["start_date"].dt.to_period("M").dt.to_timestamp()
    expanded_promos = (
        expanded.groupby(["product_id", "month_start"], as_index=False)
        .agg(promo_discount=("discount_pct", "max"))
    )
    expanded_promos["promo_discount"] = expanded_promos["promo_discount"] / 100.0

    observed_promos = (
        promo_sales.groupby(["product_id", "month_start"], as_index=False)
        .agg(observed_discount=("promo_discount", "max"), promo_events=("promo_id", "nunique"))
    )

    monthly = expanded_promos.merge(observed_promos, on=["product_id", "month_start"], how="outer")
    monthly["promo_intensity"] = monthly["observed_discount"].fillna(monthly["promo_discount"]).fillna(0.0).clip(lower=0.0, upper=0.8)
    monthly["supplier_delay_flag"] = 0
    return monthly[["product_id", "month_start", "promo_intensity", "supplier_delay_flag"]].sort_values(
        ["product_id", "month_start"]
    ).reset_index(drop=True)


def load_raw_data(paths: RawPaths) -> dict[str, pd.DataFrame]:
    raw_data = {
        "products": pd.read_csv(paths.products),
        "sales": pd.read_csv(paths.sales, parse_dates=["date"]),
        "inventory": pd.read_csv(paths.inventory, parse_dates=["month_start"]),
        "promotions": pd.read_csv(paths.promotions, parse_dates=["month_start"]),
    }
    logger.info("loaded raw data | %s", {name: len(frame) for name, frame in raw_data.items()})
    return raw_data


def load_external_signals(path: str | Path) -> pd.DataFrame | None:
    signal_path = Path(path)
    if not signal_path.exists():
        logger.info("no external signals file found at %s", signal_path)
        return None

    external = pd.read_csv(signal_path, parse_dates=["month_start"])
    required = {"month_start"}
    missing = required.difference(external.columns)
    if missing:
        raise ValueError(f"external signals file is missing columns: {sorted(missing)}")

    if "product_id" in external.columns:
        external["product_id"] = external["product_id"].astype(str).str.strip()

    logger.info("loaded external signals | rows=%s path=%s", len(external), signal_path)
    return external