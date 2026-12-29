"""Fetch archive directory and the preferred-speed records only. No extraction by path."""
from common import *
import struct,zlib,zipfile,xml.etree.ElementTree as ET
import urllib.request as net
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone

BASE=ROOT/'ops'
RAW=ROOT/'reference'
DEV=P['gates']['human']['development_ids']
INDEP=P['gates']['human']['independent_ids']

def get(url,span=None):
    headers={'User-Agent':'Myo-NMI research/1.0'}
    if span:headers['Range']=f'bytes={span[0]}-{span[1]}'
    with net.urlopen(net.Request(url,headers=headers),timeout=90) as f:
        if span:
            if f.status!=206 or f.headers.get('Content-Range')!=f'bytes {span[0]}-{span[1]}/{span[2]}':
                raise IOError('archive range not honored')
            n=span[1]-span[0]+1
            result=f.read(n+1)
            if len(result)!=n:raise IOError('short response')
            return result
        if f.status!=200:raise IOError(f.status)
        return f.read(4000000)

def asset(name,url,span=None):
    p=BASE/name
    if not p.exists():
        with atomic(p) as f:f.write(get(url,span))
    return p

def lookup():
    meta=read(asset('fig_lookup.json','https://api.figshare.com/v2/articles/19714639/versions/1'))
    x=meta['files'][0]
    p=asset('trial_look_up.xlsx',x['download_url'])
    assert sha(p) and hashlib.md5(p.read_bytes()).hexdigest()==x['computed_md5']=='b760c6a0c9a1493c3e42101348034c08'
    with zipfile.ZipFile(p) as f:
        strings=[''.join(x.itertext()) for x in ET.fromstring(f.read('xl/sharedStrings.xml'))]
        rows=[]
        for row in ET.fromstring(f.read('xl/worksheets/sheet1.xml')).findall('.//{*}row'):
            data=[strings[int(c.findtext('{*}v'))] if c.get('t')=='s' else c.findtext('{*}v')
                  for c in row if c.findtext('{*}v')]
            if data:rows.append(data)
    assert rows[0][:3]==['Trial Number','Speed (m/s)','Walking Experiment']
    g=P['gates']['human']
    selected,=[r for r in rows[1:] if float(r[1])==g['speed_m_s'] and r[2].casefold()==g['condition'].casefold()]
    assert int(selected[0])==g['table2_trial']
    return dict(doi=meta['doi'],license=meta['license']['name'],table_sha256=sha(p),selected=selected,
                excluded=[r for r in rows[1:] if float(r[1])==g['speed_m_s'] and r!=selected])

def directory():
    match=lookup()
    meta=read(asset('level3.json','https://api.figshare.com/v2/articles/21341784/versions/1'))
    obj,=meta['files']
    size=obj['size'];url=obj['download_url']
    assert obj['id']==37875495 and size==9049819368
    path=asset('central.zip.part',url,(size-131072,size-1,size))
    # ZIP64 archive has a nonstandard zero value for number of disks. Read central entries
    # only, then check each member's local header, length and CRC32 before saving its bytes.
    raw=path.read_bytes()
    assert len(raw)==131072 and raw[-98:-94]==b'PK\x06\x06'
    start=int.from_bytes(raw[-50:-42],'little')-(size-len(raw))
    records={}
    for entry in raw[start:].split(b'PK\x01\x02')[1:]:
        h=struct.unpack('<6H3I5H2I',entry[:42])
        name=entry[42:42+h[9]].decode()
        offset=h[-1]
        if offset==0xffffffff:
            ext=entry[42+h[9]:42+h[9]+h[10]]
            assert ext[:4]==b'\x01\x00\x08\x00'
            offset=int.from_bytes(ext[4:12],'little')
        records[name]=dict(offset=offset,crc=h[6],csize=h[7],length=h[8],method=h[3])
    assert len(records)==343
    match.update(archive_doi=meta['doi'],archive_license=meta['license']['name'],
                 archive_size=size,central_sha256=sha(path),dev_ids=DEV,sealed_ids=INDEP,
                 accessed=datetime.now(timezone.utc).date().isoformat(),integrity='per-member CRC32 and local SHA256; partial archive')
    put(RAW/'condition.json',match)
    return int(match['selected'][0]),records,size,url

def fetch(i,info):
    trial,files,size,url=info
    assert i in DEV+INDEP
    name,item=next((n,x) for n,x in files.items() if n.endswith(f'/p{i}export_T{trial:02}.mat'))
    out=RAW/('development' if i in DEV else 'sealed')/Path(name).name
    if out.exists():
        rec=read(out.with_suffix('.json'))
        if rec['sha256']!=sha(out):raise ValueError('corruption')
        return
    pos=item['offset'];n=item['csize']
    assert n<40000000 and item['method']==8 and item['length']<50000000
    for attempt in range(3):
        try:
            data=get(url,(pos,pos+n+511,size))
            assert data[:4]==b'PK\x03\x04'
            a,b=struct.unpack('<HH',data[26:30])
            assert data[30:30+a].decode()==name
            begin=30+a+b
            blob=zlib.decompress(data[begin:begin+n],-15)
            if len(blob)!=item['length'] or zlib.crc32(blob)!=item['crc']:raise IOError('bad CRC')
            with atomic(out) as f:f.write(blob)
            put(out.with_suffix('.json'),dict(**item,sha256=sha(out),member=name,id=i,trial=trial))
            print('verified',i,len(blob),flush=True)
            return
        except Exception as e:
            print(i,attempt,type(e).__name__,getattr(e,'code',str(e)[:40] if isinstance(e,OSError) else ''),flush=True)
            if attempt==2:raise
            time.sleep(3*2**attempt)

if __name__=='__main__':
    info=directory()
    print(info[0],len(info[1]),flush=True)
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(lambda i:fetch(i,info),DEV+INDEP))

