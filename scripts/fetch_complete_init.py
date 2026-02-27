#!/usr/bin/env python
"""
完整初始场下载脚本

下载所有三个模型 (FuXi, GraphCast, AIFS) 需要的变量
支持指定日期范围，06Z初始场
降水数据下载00/06/12/18四个时刻，作差得到6小时降雨量

使用方法:
cd /data2/home/hf01/py/uv/earth2studio-project
source .venv/bin/activate
HTTP_PROXY=http://127.0.0.1:7897 HTTPS_PROXY=http://127.0.0.1:7897 python scripts/fetch_complete_init.py
"""

import os
import time
from pathlib import Path
from datetime import datetime, timedelta
import xarray as xr
import numpy as np
import cdsapi
from loguru import logger

# 气压层 (13层)
PRESSURE_LEVELS = [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000]

# 指定的时间范围
DATE_RANGES = [
    {"start": "2023-12-25", "end": "2023-12-29"},
    {"start": "2024-04-03", "end": "2024-05-09"},
    {"start": "2024-07-12", "end": "2024-07-31"},
    {"start": "2024-08-22", "end": "2024-10-11"},
    {"start": "2024-10-20", "end": "2024-10-31"},
]

# 输出目录
OUTPUT_DIR = Path("/data2/home/hf01/py/uv/earth2studio-project/output/era5_init_complete")
CACHE_DIR = Path("/data2/home/hf01/.cache/earth2studio/cds_grib_complete")

# 降水下载的时刻（用于计算6小时降雨量）
PRECIP_TIMES = ["00:00", "06:00", "12:00", "18:00"]


def get_all_needed_dates():
    """获取所有需要的日期"""
    all_dates = set()
    for date_range in DATE_RANGES:
        start_dt = datetime.strptime(date_range["start"], "%Y-%m-%d")
        end_dt = datetime.strptime(date_range["end"], "%Y-%m-%d")
        current_dt = start_dt
        while current_dt <= end_dt:
            all_dates.add(current_dt.strftime("%Y-%m-%d"))
            current_dt += timedelta(days=1)
    return sorted(all_dates)


def fetch_precipitation_6hourly(date_str, c):
    """
    获取指定日期的6小时降雨量（通过作差计算）
    返回: 06, 12, 18 三个时刻的6小时降雨量
    """
    dt = datetime.strptime(date_str, "%Y-%m-%d")
    year = str(dt.year)
    month = f"{dt.month:02d}"
    day = f"{dt.day:02d}"

    logger.info(f"  下载降水数据（4个时刻）...")

    # 下载4个时刻的累积降水
    tp_data = {}
    for time_str in PRECIP_TIMES:
        grib_file = CACHE_DIR / f"tp_{year}{month}{day}_{time_str.replace(':', '')}.grib"

        try:
            c.retrieve(
                'reanalysis-era5-single-levels',
                {
                    'product_type': 'reanalysis',
                    'format': 'grib',
                    'variable': 'total_precipitation',
                    'year': year,
                    'month': month,
                    'day': day,
                    'time': time_str,
                },
                str(grib_file)
            )

            ds = xr.open_dataset(grib_file, engine='cfgrib')
            var_name = list(ds.data_vars)[0]
            # ERA5降水单位是m，转换为mm
            tp_data[time_str] = ds[var_name].values * 1000  # m -> mm
            ds.close()
        except Exception as e:
            logger.warning(f"    {time_str} 降水下载失败: {e}")
            continue

    if len(tp_data) < 4:
        logger.warning(f"  降水数据不完整，跳过差分计算")
        return {}

    # 计算差分得到6小时降雨量
    # 06时刻: tp_06 - tp_00 = 00-06时段降雨
    # 12时刻: tp_12 - tp_06 = 06-12时段降雨
    # 18时刻: tp_18 - tp_12 = 12-18时段降雨
    precip_6h = {}

    time_pairs = [
        ("06:00", "00:00", "precip_00-06"),
        ("12:00", "06:00", "precip_06-12"),
        ("18:00", "12:00", "precip_12-18"),
    ]

    for t2, t1, var_name in time_pairs:
        if t2 in tp_data and t1 in tp_data:
            # 差分，确保非负
            diff = tp_data[t2] - tp_data[t1]
            diff = np.maximum(diff, 0)  # 降水不能为负
            precip_6h[var_name] = diff
            logger.info(f"    {var_name}: min={diff.min():.2f}, max={diff.max():.2f}, mean={diff.mean():.2f} mm")

    return precip_6h


def fetch_complete_era5(date_str, output_file):
    """获取完整的ERA5数据（包含所有模型需要的变量）"""

    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    dt = datetime.strptime(date_str, "%Y-%m-%d")
    year = str(dt.year)
    month = f"{dt.month:02d}"
    day = f"{dt.day:02d}"
    hour = "06"  # 使用06Z的数据作为初始场

    logger.info(f"获取 ERA5 完整数据: {date_str} {hour}Z")
    logger.info(f"输出文件: {output_file}")

    c = cdsapi.Client()

    datasets = {}
    lats, lons = None, None

    # 1. 获取气压层变量 (z, t, u, v, r, w, q)
    logger.info("[1/4] 获取气压层变量...")
    pressure_vars = {
        'z': 'geopotential',
        't': 'temperature',
        'u': 'u_component_of_wind',
        'v': 'v_component_of_wind',
        'r': 'relative_humidity',
        'w': 'vertical_velocity',
        'q': 'specific_humidity',
    }

    for short_name, cds_name in pressure_vars.items():
        logger.info(f"  下载 {short_name} ({cds_name})...")
        grib_file = CACHE_DIR / f"{short_name}_{year}{month}{day}_{hour}.grib"

        try:
            c.retrieve(
                'reanalysis-era5-pressure-levels',
                {
                    'product_type': 'reanalysis',
                    'format': 'grib',
                    'variable': cds_name,
                    'pressure_level': PRESSURE_LEVELS,
                    'year': year,
                    'month': month,
                    'day': day,
                    'time': f'{hour}:00',
                },
                str(grib_file)
            )

            ds = xr.open_dataset(grib_file, engine='cfgrib')
            var_name = list(ds.data_vars)[0]

            if lats is None:
                lats = ds.latitude.values
                lons = ds.longitude.values

            for level in PRESSURE_LEVELS:
                try:
                    level_data = ds.sel(isobaricInhPa=level)
                    var_key = f"{short_name}{level}"
                    datasets[var_key] = level_data[var_name].values
                except:
                    pass

            ds.close()
        except Exception as e:
            logger.warning(f"  {short_name} 下载失败: {e}")
            continue

    # 2. 获取地表变量
    logger.info("[2/4] 获取地表变量...")
    surface_vars = {
        't2m': '2m_temperature',
        'u10m': '10m_u_component_of_wind',
        'v10m': '10m_v_component_of_wind',
        'd2m': '2m_dewpoint_temperature',
        'msl': 'mean_sea_level_pressure',
        'sp': 'surface_pressure',
        'skt': 'skin_temperature',
        'tcw': 'total_column_water',
    }

    for short_name, cds_name in surface_vars.items():
        logger.info(f"  下载 {short_name}...")
        grib_file = CACHE_DIR / f"{short_name}_{year}{month}{day}_{hour}.grib"

        try:
            c.retrieve(
                'reanalysis-era5-single-levels',
                {
                    'product_type': 'reanalysis',
                    'format': 'grib',
                    'variable': cds_name,
                    'year': year,
                    'month': month,
                    'day': day,
                    'time': f'{hour}:00',
                },
                str(grib_file)
            )

            ds = xr.open_dataset(grib_file, engine='cfgrib')
            var_name = list(ds.data_vars)[0]
            datasets[short_name] = ds[var_name].values

            ds.close()
        except Exception as e:
            logger.warning(f"  {short_name} 下载失败: {e}")
            continue

    # 3. 获取土壤变量 (AIFS需要)
    logger.info("[3/4] 获取土壤变量...")
    soil_vars = {
        'stl1': 'soil_temperature_level_1',
        'stl2': 'soil_temperature_level_2',
        'swvl1': 'volumetric_soil_water_layer_1',
        'swvl2': 'volumetric_soil_water_layer_2',
    }

    for short_name, cds_name in soil_vars.items():
        grib_file = CACHE_DIR / f"{short_name}_{year}{month}{day}_{hour}.grib"

        try:
            c.retrieve(
                'reanalysis-era5-single-levels',
                {
                    'product_type': 'reanalysis',
                    'format': 'grib',
                    'variable': cds_name,
                    'year': year,
                    'month': month,
                    'day': day,
                    'time': f'{hour}:00',
                },
                str(grib_file)
            )

            ds = xr.open_dataset(grib_file, engine='cfgrib')
            var_name = list(ds.data_vars)[0]
            datasets[short_name] = ds[var_name].values
            ds.close()
        except Exception as e:
            logger.warning(f"  {short_name} 下载失败: {e}")
            continue

    # 4. 获取降水（6小时降雨量，通过差分计算）
    logger.info("[4/4] 获取降水数据...")
    precip_6h = fetch_precipitation_6hourly(date_str, c)

    # 将6小时降水数据合并到datasets
    for var_name, data in precip_6h.items():
        datasets[var_name] = data

    # 创建数据集
    logger.info("创建合并数据集...")

    variable_list = []
    for var in ['z', 't', 'u', 'v', 'r', 'w', 'q']:
        for level in PRESSURE_LEVELS:
            var_key = f"{var}{level}"
            if var_key in datasets:
                variable_list.append(var_key)

    for var in ['t2m', 'u10m', 'v10m', 'd2m', 'msl', 'sp', 'skt', 'tcw', 'stl1', 'stl2', 'swvl1', 'swvl2']:
        if var in datasets:
            variable_list.append(var)

    # 添加6小时降水变量
    for var in ['precip_00-06', 'precip_06-12', 'precip_12-18']:
        if var in datasets:
            variable_list.append(var)

    if lats is None:
        logger.error("无法获取经纬度数据")
        return None

    data_vars = {}
    for var_name in variable_list:
        data_vars[var_name] = (['latitude', 'longitude'], datasets[var_name])

    coords = {
        'latitude': lats,
        'longitude': lons,
    }

    merged_ds = xr.Dataset(data_vars, coords=coords)
    merged_ds.attrs['time'] = f"{date_str}T{hour}:00:00"
    merged_ds.attrs['source'] = 'ERA5 via CDS'
    merged_ds.attrs['description'] = '6-hourly precipitation calculated by differencing accumulated values'

    # 保存
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    merged_ds.to_netcdf(output_file)

    logger.info(f"完成! 变量数: {len(variable_list)}")
    return output_file


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("="*60)
    logger.info("完整ERA5初始场下载 (06Z, 6小时降雨量)")
    logger.info("="*60)

    all_dates = get_all_needed_dates()
    logger.info(f"需要下载 {len(all_dates)} 个日期")

    # 打印日期范围
    logger.info("日期范围:")
    for dr in DATE_RANGES:
        logger.info(f"  {dr['start']} 至 {dr['end']}")

    # 检查已存在的文件
    existing = set()
    for f in OUTPUT_DIR.glob("era5_init_*.nc"):
        date_str = f.stem.replace("era5_init_", "").replace(".nc", "")
        existing.add(date_str)

    dates_to_download = [d for d in all_dates if d not in existing]
    logger.info(f"已有: {len(existing)} 个, 需下载: {len(dates_to_download)} 个")

    if not dates_to_download:
        logger.info("所有文件已存在，无需下载")
        return

    success_count = 0
    failed = []

    for i, date_str in enumerate(dates_to_download):
        logger.info(f"\n[{i+1}/{len(dates_to_download)}] 下载 {date_str}")

        output_file = OUTPUT_DIR / f"era5_init_{date_str}.nc"

        try:
            fetch_complete_era5(date_str, output_file)
            success_count += 1
            # 稍微等待，避免API限流
            time.sleep(3)
        except Exception as e:
            logger.error(f"失败: {e}")
            failed.append(date_str)

    logger.info("\n" + "="*60)
    logger.info("下载完成")
    logger.info(f"成功: {success_count}/{len(dates_to_download)}")
    if failed:
        logger.warning(f"失败: {failed}")
    logger.info("="*60)


if __name__ == "__main__":
    main()
