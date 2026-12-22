import json,glob,re,sys
H=[h for f in glob.glob('hits/*.json') for h in json.load(open(f))]
print('total',len(H))
from collections import Counter
print(Counter(h['lic'] for h in H).most_common(8))
OK=('by','cc0','by-sa')
cats={
 'twin otter':r'twin.?otter|dhc-?6','caravan':r'cessna.?208|caravan','as350':r'as-?350|ecureuil|h-?125|squirrel','helicopter':r'helicopter',
 'skydiver':r'skydiv|parachutist','parachute':r'parachut|paraglid','wingsuit/jumpsuit':r'wingsuit|jumpsuit','helmet':r'full.?face|motorcycle helmet','altimeter':r'altimeter',
 'burj':r'burj','atlantis':r'atlantis.*(palm|dubai|hotel)|(palm|dubai).*atlantis','dubai':r'dubai|cayan|marina 101|princess tower|jumeirah','ferris':r'ferris|ain dubai',
 'palm tree':r'date palm|palm tree|washingtonia','spruce':r'spruce|larch|fir tree|conifer','yacht':r'yacht','speedboat':r'speed.?boat|motor.?boat|jet.?ski','dhow/sail':r'dhow|sail.?boat',
 'chalet':r'chalet|alpine house','nepal':r'stupa|prayer flag|sherpa','windsock':r'windsock','beach':r'sun.?bed|sunlounger|beach umbrella|parasol','bush plane':r'bush plane|pilatus|turboprop',
 'cliff scan':r'cliff|sandstone|rock scan'}
for c,p in cats.items():
    r=re.compile(p,re.I)
    m=[h for h in H if r.search(h['name']) or (c in('twin otter','as350','skydiver','burj','atlantis','caravan','altimeter') and r.search(h['tags']))]
    m=[h for h in m if h['lic'] in OK]
    m.sort(key=lambda h:-(h['likes']*20+h['views']*0.05+min(h['faces'],300000)/2000))
    print(f'\n## {c} ({len(m)})')
    for h in m[:int(sys.argv[1]) if len(sys.argv)>1 else 7]:
        a=h['arch']; print(f"{h['uid']} | {h['name'][:48]} | {h['lic']} | {h['user']} | f{h['faces']} | L{h['likes']} V{h['views']} | {round((a.get('size') or 0)/1e6,1)}MB tex{a.get('textureCount')}@{a.get('textureMaxResolution')} anim{h['anim']}")
