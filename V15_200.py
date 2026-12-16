from pathlib import Path
import csv,sqlite3,json,hashlib,time,sys,os
from urllib.parse import urlencode
from urllib.request import urlopen
from urllib.error import HTTPError
ids=[68269, 86574, 5658, 81385, 66418, 1679, 50392, 17019, 74793, 31906, 66663, 1142, 13561, 86276, 90529, 66261, 81059, 1120, 441, 994, 661, 92337, 76231, 9269, 90650, 89889, 92096, 3363, 81270, 114, 8502, 82657, 72424, 84722, 91196, 77265, 7306, 76299, 73691, 77696, 70190, 7734, 972, 1992, 87690, 85256, 64608, 2311, 50338, 72839, 1157, 1270, 67005, 72407, 81976, 1613, 17758, 9896, 86345, 89444, 55940, 7080, 90739, 17294, 85156, 85459, 87751, 91176, 83552, 78279, 87874, 72748, 132, 66244, 82727, 91377, 85698, 87842, 73349, 91686, 2513, 1502, 88508, 9079, 90808, 89036, 91452, 92398, 92358, 89318, 89755, 91244, 8831, 13099, 90316, 281, 90535, 83234, 82632, 75266, 85172, 8049, 13196, 6394, 73803, 784, 6858, 87776, 77673, 75289, 84472, 79348, 90666, 74437, 87282, 8912, 78106, 77834, 13906, 65753, 2563, 895, 12088, 88608, 73809, 8126, 88535, 89510, 87981, 75311, 10278, 23732, 81086, 92202, 89785, 1466, 88576, 13513, 68425, 8118, 18267, 73398, 76182, 78451, 85168, 41725, 76267, 87768, 12892, 25459, 88738, 64603, 88742, 89001, 75794, 3012, 70228, 89810, 19265, 75614, 90434, 75971, 88309, 1478, 86282, 73337, 63539, 89899, 818, 66991, 89580, 81209, 19203, 64140, 90981, 2789, 16882, 85864, 85986, 85876, 78047, 87972, 89154, 92031, 87622, 18488, 88024, 86606, 1731, 73865, 70745, 74219, 90441, 67421, 89909, 13089, 89435, 64612, 83988, 58743]
def main():
    root=Path(__file__).resolve().parent
    db=root/'private/faq.sqlite'
    if not db.exists():sys.exit('V15_200.py dosyasini app.py yanina koyun.')
    if hashlib.sha256(db.read_bytes()).hexdigest()!='b8660732185b0b6d2b65ec262274110b6321944013491b5209337d20c66a79a6':sys.exit('V15 veri surumu farkli.')
    c=sqlite3.connect(db.as_uri()+'?mode=ro',uri=True)
    out=root/'outputs/akademik/local_auto.csv'
    out.parent.mkdir(parents=True,exist_ok=True)
    fields=['doc_id','rank5','hit5','mrr5','ms']
    rows=[]
    if out.exists():
        with out.open(encoding='utf-8-sig',newline='') as f:
            reader=csv.DictReader(f)
            rows=list(reader)
            if reader.fieldnames!=fields or [int(r['doc_id']) for r in rows]!=ids[:len(rows)]:sys.exit('Farkli CSV mevcut. Dosya korunuyor.')
    mode='Quality search V15 auto'
    for i in ids[len(rows):]:
        q=c.execute('select question from silver_faq where doc_id=?',(i,)).fetchone()[0]
        w=max(q.split(),key=len);k=len(w)//2
        typo=q.replace(w,w[:k]+w[k+1:],1)
        url='http://127.0.0.1:8765/api/search?'+urlencode(dict(q=typo,method=mode,k=5))
        print('Sorgu',len(rows)+1,'/ 200',flush=True)
        for attempt in range(4):
            try:
                start=time.perf_counter()
                with urlopen(url,timeout=300) as f:d=json.load(f)
                ms=(time.perf_counter()-start)*1000
                break
            except HTTPError as e:
                if e.code not in (429,503) or attempt==3:raise
                time.sleep(15)
        if d.get('method')!=mode or not isinstance(d.get('results'),list):sys.exit('V15 auto yaniti dogrulanamadi.')
        found=[int(x['doc_id']) for x in d['results']]
        if len(found)>5 or len(set(found))!=len(found):sys.exit('Gecersiz siralama')
        rank=found.index(i)+1 if i in found else 0
        rows.append(dict(doc_id=i,rank5=rank,hit5=int(rank>0),mrr5=1/rank if rank else 0,ms=ms))
        temp=out.with_suffix('.tmp')
        with temp.open('w',encoding='utf8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
        os.replace(temp,out)
    print('Tamamlandi. Hit@5: {:.2%} MRR@5: {:.5f}'.format(sum(int(r['hit5']) for r in rows)/200,sum(float(r['mrr5']) for r in rows)/200))
    print(out)
if __name__=='__main__':main()
