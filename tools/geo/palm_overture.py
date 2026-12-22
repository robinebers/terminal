"""Overture Maps buildings + parts for the detail window (heights complement)."""
from palm_common import *
import duckdb
R='2026-12-16.0'
c=duckdb.connect(); c.execute("INSTALL httpfs; LOAD httpfs; INSTALL spatial; LOAD spatial; SET s3_region='us-west-2'; SET threads=3; SET memory_limit='3GB'")
for t in ('building','building_part'):
    p=f'{CACHE}/overture_{t}.parquet'
    if os.path.exists(p): continue
    src=f"read_parquet('s3://overturemaps-us-west-2/release/{R}/theme=buildings/type={t}/*',hive_partitioning=1)"
    print([r[0] for r in c.execute(f'describe select * from {src}').fetchall()],flush=True)
    c.execute(f"""COPY (SELECT id, sources, names.primary AS name, height, min_height, num_floors, roof_shape, roof_height, facade_color, facade_material, roof_color, ST_AsWKB(geometry) AS wkb,
      {'class, subtype, has_parts' if t=='building' else 'building_id'} FROM {src}
      WHERE bbox.xmin>54.95 AND bbox.xmax<55.45 AND bbox.ymin>24.93 AND bbox.ymax<25.35) TO '{p}' (FORMAT parquet)""")
    print(t,c.execute(f"select count(*),count(height),count(num_floors) from '{p}'").fetchall(),flush=True)
