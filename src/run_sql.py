import sqlite3,re
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];out=ROOT/'outputs/sql';out.mkdir(exist_ok=True)
with sqlite3.connect(ROOT/'private/warehouse.sqlite') as c:
 for name,sql in re.findall(r'-- ([^\n]+)\n([^;]+);',(ROOT/'sql/v6_queries.sql').read_text()):
  df=pd.read_sql_query(sql,c);df.to_csv(out/('v6_'+name+'.csv'),index=False);print(name,df.shape)
