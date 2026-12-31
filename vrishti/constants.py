"""Fixed choices shared by training and the release package."""

ERA5_VARS = (
    "total_precipitation_6hr",
    "total_column_water_vapour",
    "integrated_vapor_transport",
    "total_column_water",
    "mean_sea_level_pressure",
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "2m_temperature",
)
# D008: IMD day d <-> ERA5 steps at d-1 12UTC, d-1 18UTC, d 00UTC, d 06UTC
ALIGN_OFFSETS_H = (-12, -6, 0, 6)
HEAVY_MM = 64.5
VERY_HEAVY_MM = 115.6
