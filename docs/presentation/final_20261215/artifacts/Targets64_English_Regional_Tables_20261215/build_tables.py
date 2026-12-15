"""English presentation tables, one table for each of the six evaluation regions."""
from pathlib import Path
import collections, csv, hashlib, html, json, os, re, sys, zipfile

OUT=Path(__file__).resolve().parent
SOURCE=OUT.parent/'Evaluation_Targets64_Final_20261213'
os.environ['MPLCONFIGDIR']=str(OUT/'.mplconfig')
sys.path.insert(0,str(OUT.parent/'_plot_dependencies'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.font_manager import FontProperties

NAMES={
 '강동구':'Gangdong-gu','영통동':'Yeongtong-dong','중2동':'Jung 2-dong','고색동':'Gosaek-dong',
 '고촌읍':'Gochon-eup','숭의':'Sungui','경안동':'Gyeongan-dong','이동읍':'Idong-eup',
 '보산동':'Bosan-dong','대부동':'Daebu-dong','비전동':'Bijeon-dong','평택항':'Pyeongtaek Port',
 '연천':'Yeoncheon','가평':'Gapyeong','설악면':'Seorak-myeon','석모리':'Seongmo-ri',
 '문평동':'Munpyeong-dong','정림동':'Jeongnim-dong','용담동':'Yongdam-dong','소이면':'Soi-myeon',
 '성연면':'Seongyeon-myeon','송산면':'Songsan-myeon','이원면':'Iwon-myeon','홍성읍':'Hongseong-eup',
 '금산읍':'Geumsan-eup','장락동':'Jangnak-dong','파도리':'Pado-ri','태안읍':'Taean-eup',
 '철원(DMZ)':'Cheorwon (DMZ)','영월읍':'Yeongwol-eup','황지동':'Hwangji-dong',
 '옥천동':'Okcheon-dong','남양동':'Namyang-dong','상리':'Sang-ri',
 '평동':'Pyeong-dong','화순읍':'Hwasun-eup','혁신동':'Hyeoksin-dong','삼일동':'Samil-dong',
 '옥산면':'Oksan-myeon','요촌동':'Yochon-dong','장흥읍':'Jangheung-eup','삼기면':'Samgi-myeon',
 '죽항동':'Jukhang-dong','영광읍':'Yeonggwang-eup','진도읍':'Jindo-eup','신지면':'Sinji-myeon',
 '삼방동':'Sambang-dong','웅촌면':'Ungchon-myeon','대명동':'Daemyeong-dong','녹산동':'Noksan-dong',
 '회동동':'Hoedong-dong','야음동':'Yaeum-dong','가야읍':'Gaya-eup','보덕동':'Bodeok-dong',
 '진미동':'Jinmi-dong','대송동':'Daesong-dong','웅남동':'Ungnam-dong','송도동':'Songdo-dong',
 '함양읍':'Hamyang-eup','평화남산동':'Pyeonghwanamsan-dong','화양읍':'Hwayang-eup',
 '강구면':'Ganggu-myeon','성산읍':'Seongsan-eup','고산리':'Gosan-ri'}
PROVINCES={'서울':'Seoul','경기':'Gyeonggi','인천':'Incheon','대전':'Daejeon','충북':'North Chungcheong',
 '충남':'South Chungcheong','강원':'Gangwon','광주':'Gwangju','전남':'South Jeolla','전북':'North Jeolla',
 '경남':'South Gyeongsang','울산':'Ulsan','대구':'Daegu','부산':'Busan','경북':'North Gyeongsang','제주':'Jeju'}
MUNICIPALITIES={'서울':'Seoul','수원시':'Suwon','부천시':'Bucheon','김포시':'Gimpo','인천':'Incheon',
 '광주시':'Gwangju','용인시':'Yongin','동두천시':'Dongducheon','안산시':'Ansan','평택시':'Pyeongtaek',
 '연천군':'Yeoncheon','가평군':'Gapyeong','강화군':'Ganghwa','대전':'Daejeon','청주시':'Cheongju',
 '음성군':'Eumseong','서산시':'Seosan','당진시':'Dangjin','태안군':'Taean','홍성군':'Hongseong',
 '금산군':'Geumsan','제천시':'Jecheon','철원군':'Cheorwon','영월군':'Yeongwol','태백시':'Taebaek',
 '강릉시':'Gangneung','삼척시':'Samcheok','고성군':'Goseong','광주':'Gwangju','화순군':'Hwasun',
 '전주시':'Jeonju','여수시':'Yeosu','군산시':'Gunsan','김제시':'Gimje','장흥군':'Jangheung',
 '익산시':'Iksan','남원시':'Namwon','영광군':'Yeonggwang','진도군':'Jindo','완도군':'Wando',
 '김해시':'Gimhae','울산':'Ulsan','대구':'Daegu','부산':'Busan','함안군':'Haman','경주시':'Gyeongju',
 '구미시':'Gumi','창원시':'Changwon','포항시':'Pohang','함양군':'Hamyang','김천시':'Gimcheon',
 '청도군':'Cheongdo','영덕군':'Yeongdeok','서귀포시':'Seogwipo','제주시':'Jeju'}

source_files=[SOURCE/'selected_targets64.csv',SOURCE/'TARGETS64_HANDOFF_v3.md']
source_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files}
with source_files[0].open(encoding='utf-8-sig',newline='') as stream: source=list(csv.DictReader(stream))
assert len(source)==64 and len({x['station_key'] for x in source})==64
HEADERS=['Group','Station ID','Station name','Province / municipality','Region','Network density','Coastal / inland']
rows=[];translation=[]
for item in source:
    row=['Original 12' if item['is_existing12']=='True' else 'Added 52',item['station_key'],NAMES[item['station_name']],
         PROVINCES[item['sido']]+' / '+MUNICIPALITIES[item['city']],item['region_group'],
         {'dense':'Dense','normal':'Moderate','sparse':'Sparse'}[item['density_tier']],
         'Coastal' if item['coastal']=='True' else 'Inland']
    assert all(not re.search('[가-힣]',cell) for cell in row)
    rows.append(row)
    translation.append({'station_key':item['station_key'],'station_name_ko':item['station_name'],
                        'station_name_en':row[2],'province_ko':item['sido'],'municipality_ko':item['city'],
                        'province_municipality_en':row[3]})
assert collections.Counter(x[0] for x in rows)=={'Original 12':12,'Added 52':52}
REGIONS=[('Capital',16),('Chungcheong',12),('Gangwon',6),('Honam',12),('Yeongnam',16),('Jeju',2)]
assert collections.Counter(x[4] for x in rows)==dict(REGIONS)

FONT=FontProperties(fname=r'C:/Windows/Fonts/arial.ttf',size=16)
BOLD=FontProperties(fname=r'C:/Windows/Fonts/arialbd.ttf',size=16)
plt.rcParams.update({'font.family':'Arial','svg.fonttype':'path','axes.unicode_minus':False})
NAVY='#1F3447';GRID='#D5DDE7';WIDTH=1800;MARGIN=18;ROW=47;HEADER=47
FRACTIONS=[.095,.13,.20,.255,.115,.105,.10]
assert abs(sum(FRACTIONS)-1)<1e-10
X=[MARGIN]
for fraction in FRACTIONS:X.append(X[-1]+(WIDTH-2*MARGIN)*fraction)
files=[];parts=[]

def render(stem,data):
    height=2*MARGIN+HEADER+ROW*len(data)
    fig=plt.figure(figsize=(WIDTH/100,height/100),facecolor='white')
    ax=fig.add_axes([0,0,1,1]);ax.set_xlim(0,WIDTH);ax.set_ylim(height,0);ax.axis('off')
    text_items=[]
    for r,values in enumerate([HEADERS]+data):
        y=MARGIN+(0 if r==0 else HEADER+(r-1)*ROW)
        for col,value in enumerate(values):
            left,right=X[col:col+2];h=HEADER if r==0 else ROW
            ax.add_patch(Rectangle((left,y),right-left,h,facecolor=NAVY if r==0 else 'white',edgecolor=GRID,linewidth=.75))
            centered=(r==0 or col in (0,4,5,6))
            # Compact headings fit the seven-column reference layout.
            font=BOLD.copy() if r==0 else FONT.copy()
            if r==0 and col in (5,6):font.set_size(14)
            text=ax.text((left+right)/2 if centered else left+9,y+h/2,value,
                         ha='center' if centered else 'left',va='center',fontproperties=font,
                         color='white' if r==0 else '#101010')
            text_items.append((text,left,right,y,y+h))
    fig.canvas.draw();renderer=fig.canvas.get_renderer()
    # The axes use one coordinate unit per pixel at the 100-dpi layout size.
    for text,left,right,top,bottom in text_items:
        box=text.get_window_extent(renderer)
        assert box.width<=right-left-12,(stem,text.get_text(),box.width,right-left)
        assert box.height<=bottom-top-8,(stem,text.get_text(),box.height,bottom-top)
    for suffix in ('png','svg'):
        path=OUT/f'{stem}.{suffix}';fig.savefig(path,dpi=200,facecolor='white');files.append(path.name)
    fig.savefig(OUT/f'{stem}_preview.png',dpi=100,facecolor='white');plt.close(fig)
    return {'region':data[0][4],'n_sites':len(data),'stem':stem,'station_keys':[r[1] for r in data]}

regional=[]
for i,(region,count) in enumerate(REGIONS,1):
    data=[r for r in rows if r[4]==region];assert len(data)==count
    stem=f'{i:02d}_{region.lower()}_EN';parts.append(render(stem,data));regional.append((region,data))
assert [key for part in parts for key in part['station_keys']]==[r[1] for r in rows]

def markdown_table(data):
    return '| '+' | '.join(HEADERS)+' |\n| '+' | '.join(['---']*7)+' |\n'+''.join('| '+' | '.join(r)+' |\n' for r in data)
markdown='# Evaluation Sites: Regional Tables\n\n'
for region,data in regional:markdown+=f'## {region} ({len(data)} sites)\n\n'+markdown_table(data)+'\n'
(OUT/'targets64_regional_EN.md').write_text(markdown,encoding='utf-8');files.append('targets64_regional_EN.md')

sections=[]
for region,data in regional:
    table='<thead><tr>'+''.join('<th>'+html.escape(h)+'</th>' for h in HEADERS)+'</tr></thead><tbody>'
    table+=''.join('<tr>'+''.join('<td>'+html.escape(c)+'</td>' for c in r)+'</tr>' for r in data)+'</tbody>'
    sections.append(f'<section><h2>{region} ({len(data)} sites)</h2><table>{table}</table></section>')
doc='''<!DOCTYPE html><html lang="en"><meta charset="utf-8"><title>64 Evaluation Sites by Region</title>
<style>body{font-family:Arial,sans-serif;margin:24px;color:#101010;background:white}h1{font-size:24px}h2{font-size:20px;margin-top:32px}
table{border-collapse:collapse;width:100%;font-size:15px}th,td{border:1px solid #D5DDE7;padding:10px;white-space:nowrap}
th{background:#1F3447;color:white;text-align:center}td:nth-child(1),td:nth-child(n+5){text-align:center}
@media print{section{break-after:page}table{font-size:10px}th,td{padding:5px}}</style>
<h1>64 Evaluation Sites by Region</h1><p>12 original sites + 52 additional sites. Final v3 roster.</p>'''+''.join(sections)+'</html>'
(OUT/'targets64_regional_EN.html').write_text(doc,encoding='utf-8');files.append('targets64_regional_EN.html')
(OUT/'english_label_mapping.json').write_text(json.dumps(translation,ensure_ascii=False,indent=2),encoding='utf-8');files.append('english_label_mapping.json')

readme='''# English regional tables\n\nSix region tables contain all 64 evaluation sites. Station IDs, row order, group membership, density and coastal classification are unchanged.\n\nStation names are romanized presentation labels; station IDs provide the authoritative link to the original Korean roster. These labels are not asserted to be a complete official English AirKorea station-name catalogue.\n\nFiles: 01 Capital (16), 02 Chungcheong (12), 03 Gangwon (6), 04 Honam (12), 05 Yeongnam (16), 06 Jeju (2). PNG and SVG tables use Arial and match the supplied navy-header/white-body/pale-grid style.\n\nRomanization cross-checks for less obvious names:\n- Seongmo-ri (Ganghwa): https://mapcarta.com/16017910\n- Jangnak-dong: https://dh.aks.ac.kr/~heritage/wiki/index.php/제천_장락동_칠층모전석탑\n- Sungui: https://www.michuhol.go.kr/upfiles/eBook/2015.%EA%B5%AC%EC%A0%95%ED%98%84%ED%99%A9.pdf\n- Pyeonghwanamsan-dong: https://findby.co.kr/details/39611-471504718878-st-652bacd08c641f9e38afcd47\n'''
(OUT/'README.md').write_text(readme,encoding='utf-8');files.append('README.md')
for p in source_files:assert hashlib.sha256(p.read_bytes()).hexdigest()==source_hashes[p.name]
audit={'status':'verified','n_sites':64,'n_regions':6,'columns':HEADERS,'original12':12,'additional52':52,
       'source_ids_and_order_unchanged':True,'source_sha256':source_hashes,'font':'Arial','parts':parts,'files':files}
(OUT/'audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
with zipfile.ZipFile(OUT/'Targets64_English_Regional_Tables.zip','w',zipfile.ZIP_DEFLATED) as z:
    for name in files+['audit.json']:z.write(OUT/name,name)
print(json.dumps({'status':'verified','regions':[(r,n) for r,n in REGIONS],'output_dir':str(OUT)},ensure_ascii=False,indent=2))
