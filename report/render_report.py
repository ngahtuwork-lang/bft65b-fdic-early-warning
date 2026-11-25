"""Render the report from the published notebook and aggregate evidence."""
from pathlib import Path
from statistics import median
import argparse, base64, csv, io, json, re
from xml.sax.saxutils import escape
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter as A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph,Table,TableStyle
from urllib.parse import urlparse

root=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser()
parser.add_argument('--github-url',default='')
args=parser.parse_args()
if args.github_url and not re.fullmatch(r'https://github\.com/[A-Za-z0-9-]+/[A-Za-z0-9_.-]+/?',args.github_url):
    parser.error('Enter the public repository URL on github.com.')
book=json.loads((root/'outputs/FDIC_Supervisory_Backtest.ipynb').read_bytes())
cells=book['cells']
def src(c): return ''.join(c['source'])
def lookup(begin): return next(c for c in cells if src(c).startswith(begin))
source=next(c for c in cells if '## References and how they were used' in src(c))
refs=[l[2:] for l in src(source).splitlines() if l.startswith('- ')]
e=json.loads((root/'evidence/report_tables.json').read_text(encoding='utf8'))
def development_table(name):
    with (root/'evidence/development'/f'{name}.csv').open(encoding='utf8', newline='') as stream:
        return list(csv.DictReader(stream))
pdf=root/'report/FDIC_Supervisory_Backtest.pdf'
c=Canvas(str(pdf),pagesize=A4)
c.setTitle('Bank failure early warning with FDIC Call Reports')
c.setAuthor('Nguyễn Anh Tú')
W,H=A4; L=51; width=W-2*L
navy='#141414'; teal='#141414'; grey='#434951'
fonts=Path('C:/Windows/Fonts')
serif='Times-Roman'; bold='Times-Bold'; italic='Times-Italic'
if (fonts/'times.ttf').exists():
    for face,filename in [('ReportTimes','times.ttf'),('ReportTimesBold','timesbd.ttf'),('ReportTimesItalic','timesi.ttf')]:
        pdfmetrics.registerFont(TTFont(face,str(fonts/filename)))
    serif,bold,italic='ReportTimes','ReportTimesBold','ReportTimesItalic'
    pdfmetrics.registerFontFamily(serif,normal=serif,bold=bold,italic=italic)
sans=serif
page=0; y=0
citation_groups = {
    1:'National Economics University, 2026', 2:'Federal Deposit Insurance Corporation, n.d.-a, n.d.-b, n.d.-c',
    3:'Federal Financial Institutions Examination Council, n.d.-a', 4:'Basel Committee on Banking Supervision, 2013; Little & Rubin, 2019; Wheelock & Wilson, 1995',
    5:'Correia et al., 2024', 6:'Federal Deposit Insurance Corporation, 2003; Federal Financial Institutions Examination Council, n.d.-b',
    7:'Apache Software Foundation, n.d.; Armbrust et al., 2015; Polars, n.d.', 8:'Kalibera & Jones, 2013; Mytkowicz et al., 2009',
    9:'Cawley & Talbot, 2010; James et al., 2013; Tibshirani, 1996', 10:'Carmona et al., 2019; Petropoulos et al., 2020',
    11:'Saito & Rehmsmeier, 2015', 12:'Betz et al., 2013; Sarlin, 2013; U.S. Bureau of Labor Statistics, 2025b',
    13:'Correia et al., 2025', 14:'smkwray, n.d.', 16:'Federal Financial Institutions Examination Council, 2020; Federal Reserve Bank of Minneapolis, 2011; Henryy2510, n.d.'}
def author_date(match):
    ids=[]
    for token in match[1].split(','):
        nums=list(map(int,re.findall(r'\d+',token)))
        ids.extend(range(nums[0],nums[-1]+1))
    items=sorted({v for i in ids for v in citation_groups[i].split('; ')},key=str.casefold)
    return ' ('+'; '.join(escape(v) for v in items)+').'
def para(s,size=12,font=None,color=navy,gap=8,leading=None,align=4):
    global y
    sty=ParagraphStyle('text',fontName=font or serif,fontSize=size,leading=leading or size*1.23,textColor=colors.HexColor(color),alignment=align)
    s=re.sub(r'\.? \[(S[0-9, S–-]+)\]',author_date,s)
    p=Paragraph(s,sty);_,h=p.wrap(width,2000); y-=h
    if y<42: raise ValueError(f'Page {page} overflow at {y} on {s[:40]}')
    p.drawOn(c,L,y);y-=gap
sections={2:'1. Introduction',3:'2. Data acquisition and storage',4:'3. Data quality and cohort construction',10:'4. Scalable processing',13:'5. Point-in-time feature engineering',14:'6. Model selection and supervisory evaluation',18:'7. Conclusions and implications'}
subnums={3:'2.1',4:'3.1',5:'3.2',6:'3.3',7:'3.4',8:'3.5',9:'3.6',10:'4.1',11:'4.2',12:'4.3',13:'5.1',14:'6.1',15:'6.2',16:'6.3',17:'6.4'}
def head(sec,title):
    global page,y
    if page:c.showPage()
    page+=1;y=H-54
    c.bookmarkPage(f'p{page}')
    c.addOutlineEntry(title,f'p{page}',level=0)
    c.setFillColor(colors.HexColor('#49566b'));c.setFont(italic,10)
    c.drawString(L,H-22,'BFT65B — '+('Big Data Analytics in Finance (Final Research Report)' if page==1 else 'Bank Failure Early Warning'))
    c.setFont(serif,10);c.drawRightString(W-L,H-22,'National Economics University'+(', Hanoi' if page==1 else ''))
    c.setStrokeColor(colors.black);c.setLineWidth(.5);c.line(L,H-27,W-L,H-27)
    c.setFillColor(colors.black);c.drawCentredString(W/2,22,str(page))
    if page==1:
        y=H-76
        para(title,17,bold,gap=22,align=1)
    else:
        if page in sections:para(sections[page],14,bold,gap=7,align=0)
        if page in subnums:para(subnums[page]+' '+title,12,bold,gap=9,align=0)
        elif page>=19:para((sec.split('/')[0].strip()+'. ' if page>20 else '')+title,13,bold,gap=9,align=0)
def sub(s):para(s,12,bold,navy,5,align=0)
table_number=0
def tab(caption,headers,rows,weights=None):
    global y,table_number
    table_number+=1
    para(f'Table {table_number}. {caption}',10,bold,navy,5)
    weights=weights or [1]*len(headers)
    def p(val,h):
        return Paragraph(escape(str(val)),ParagraphStyle('cell',fontName=bold if h else sans,fontSize=9.5,leading=11.4,textColor=colors.HexColor(navy)))
    data=[[p(v,True) for v in headers]]+[[p(v,False) for v in row] for row in rows]
    t=Table(data,colWidths=[width*k/sum(weights) for k in weights],hAlign='LEFT')
    t.setStyle(TableStyle([('LINEABOVE',(0,0),(-1,0),1,colors.HexColor(navy)),('LINEBELOW',(0,0),(-1,0),.5,colors.HexColor(grey)),('VALIGN',(0,0),(-1,-1),'MIDDLE'),('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),5),('LINEBELOW',(0,-1),(-1,-1),.5,colors.HexColor(grey))]))
    _,h=t.wrap(width,2000);y-=h
    if y<48:raise ValueError(f'Table exceeds page {page}')
    t.drawOn(c,L,y);y-=14
def fig(begin,caption,index=0,maxh=220):
    global y
    o=[x for x in lookup(begin)['outputs'] if 'image/png' in x.get('data',{})][index]
    im=ImageReader(io.BytesIO(base64.b64decode(o['data']['image/png'])))
    w,h=im.getSize(); scale=min(width/w,maxh/h); ww=w*scale;hh=h*scale
    y-=hh
    if y<56:raise ValueError(f'Figure exceeds page {page}')
    c.drawImage(im,L+(width-ww)/2,y,ww,hh);y-=5
    para(caption,8.5,sans,grey,12)
def foot(s):para(s,9,sans,grey)
def fmt(n):return f'{n:,.0f}'
def percent(n):return f'{100*n:.2f}%'
def reftext(s):
    s=escape(s)
    s=re.sub(r'\*\*(.*?)\*\*',r'<b>\1</b>',s)
    return re.sub(r'\[([^\]]+)\]\((https?://[^ )]+)\)',r'<link color="#007775" href="\2">\1</link>',s)
rank=e['ranking']; perf=e['metrics'];main,cap,low=perf
head('Financial Big Data Analytics  /  Individual research','Bank Failure Early Warning with FDIC Call Reports: Data Quality, Scalable Processing and Supervisory Review')
para('Nguyễn Anh Tú',12,bold,gap=3,align=1)
para('National Economics University, Hanoi, Vietnam',11,italic,gap=3,align=1)
para('Student ID 11231019 | BFT65B — Big Data Analytics in Finance | November 2026',10.5,serif,gap=3,align=1)
para('Public repository: '+escape(args.github_url or 'Pending publication'),10,serif,gap=17,align=1)
abstract = Paragraph('<br/>'.join(['<b>Abstract</b>', '<b>Purpose.</b> Which banks should a supervisor review first when staff can examine at most 3% of quarterly filings?', '<b>Design.</b> We link quarterly FDIC accounts to dated failures, compare local processing engines and select a review rule on four chronological validation windows. A positive report precedes failure by at most four quarters.', '<b>Findings.</b> On 1.66 million feature rows, Polars completed the measured workload in 5.90 seconds and pandas in 37.58 seconds. In the historical backtest, the selected model flagged 516 of 549 failed banks. Of these, 484 received a warning at least 90 days ahead.', '<b>Supervisory implications.</b> Adding a minimum score to the quarterly cap saved 4,146 reviews at the cost of one early detection. These counts cover filings from 2007Q1 through 2025Q2.', 'Keywords: bank failure, early warning, supervisory capacity, FDIC Call Reports, chronological validation']),ParagraphStyle('abstract',fontName=serif,fontSize=10.6,leading=13.3,alignment=4))
box=Table([[abstract]],colWidths=[width],style=[('BACKGROUND',(0,0),(-1,-1),colors.HexColor('#f2f3f5')),('LEFTPADDING',(0,0),(-1,-1),9),('RIGHTPADDING',(0,0),(-1,-1),9),('TOPPADDING',(0,0),(-1,-1),8),('BOTTOMPADDING',(0,0),(-1,-1),8)])
_,box_height=box.wrap(width,700);y-=box_height;box.drawOn(c,L,y);y-=12
tab('Data sources and evaluation periods',['Study record','Scope'],[
['Acquisition','FDIC BankFind Suite API, 6 November 2026; quarterly Financials and complete Failures and Institutions extracts.'],
['Raw snapshot','1,682,616 financial reports, 24,064 banks, 170 quarters; 4,117 failure/assistance entries and 27,835 institution records.'],
['Development','1984Q1–2005Q4. 2,308 distinct first failures dated in this period; 2,287 banks contribute positive reports.'],
['Evaluation','2007Q1–2025Q2, following the 2006 gap. 548 distinct first failures by closure date; 549 banks have positive evaluation reports.']], [1,3.3])
foot('<i>Notes.</i> The failure-date count uses the closure quarter. The evaluation count includes banks with a positive report in the evaluation window whose closure falls within the subsequent four quarters. Sources: FDIC BankFind and the project cohort audit. [S01, S02]')
head('Research design','From quarterly filings to a review decision')
para('For a supervisor, four correct warnings about the same institution represent one bank reached. For a review team, those warnings can represent four separate assignments. This study keeps both units throughout the pipeline.')
tab('Research questions and evidence',['Question','Evidence used to answer it'],[['Q1  Storage and computation','Equivalent CSV and Parquet queries, matched pandas and Polars feature workloads, and local Spark parity.'],['Q2  Data quality','Quarter-level schema and missingness profiles, keyed event joins, and counts of reports and failures lost at each filter.'],['Q3  Decision support','Expanding chronological validation, a development-selected operating rule, and a fixed-policy historical evaluation.']],[1,2.3])
sub('What counts as a success')
para('One observation is a bank certificate and report quarter. The label is positive if the bank fails strictly after quarter-end and no later than four quarters ahead. Closures from mergers or other structural changes do not create positive labels. A separate availability clock determines whether a supervisor could still act.')
para('Reporting dates and event definitions come from FDIC BankFind. US data support a pipeline demonstration for a Vietnamese supervisory setting. The outcome register, resolution regime and intervention powers would need local definitions before deployment.')
para('The evidence follows the order in which a supervisor could use it. Section 2 establishes what was downloaded and how a failed quarter can be recovered. Section 3 determines which banks were at risk on each decision date. Section 4 measures the cost of producing those records, and Section 5 constructs financial signals from the available history.')
para('Section 6 compares candidates at a common validation budget, locks the selected rule and evaluates it on later filings. This order matters because an apparently better model can simply issue more alerts. Section 7 considers which conclusions transfer to a Vietnamese supervisory setting and which require domestic filings and outcomes.')
para('Consider two banks with equally weak balance sheets today. One has appeared on the review list for three quarters; the other has never triggered a warning. Another alert creates work in both cases, but only the second expands the set of banks reached. Conversely, the first alert about a bank may arrive too close to closure for a review to matter. These distinctions motivate three separate outcomes throughout the report: quarterly reviews, unique institutions reached and days of actionable lead.')
head('P1  /  Acquisition and storage','A quarterly file is the unit of recovery')
para('Each quarter is paginated separately. A manifest records the API total, rows received and completion status. Recovery can replace a missing or unreadable quarter and retain intact files. A controlled retry test verifies that a second pass requests zero quarters after recovery. Keep quarterly Snappy for acquisition and recovery. For the 88-quarter archival benchmark, quarterly Zstd uses 81.52 MiB versus 111.75 MiB for quarterly Snappy; single-file Zstd uses 80.95 MiB but changes the recovery unit.')
fig('from matplotlib.ticker import PercentFormatter','Figure 1. Storage footprint and timed reads on equivalent financial records.')
para('The normalized CSV occupies about 350 MiB and Snappy Parquet about 240 MiB. Column projection and filtering are especially valuable when a query asks for a few fields in recent quarters. Compression, physical layout and reader implementation all contribute to the measured difference.')
foot('The 33 financial fields cover scale and funding, equity and regulatory capital, liquidity, loan quality, and earnings. Selected balances form the ratios and calendar changes. Raw balances and sparsely reported regulatory fields also support schema and quality checks.')
foot('Data acquisition follows BankFind and the course starter. Parquet column chunks allow projection during reads. [S01, S02, S07]')
para('The quarter is also the natural unit for checking completeness. A plausible grand total can conceal a missing quarter if another quarter was loaded twice. Comparing each file to its own API total detects the shortfall, and uniqueness of the certificate and date detects the duplication. Together these checks support the denominator of the quarterly workload rule. They cannot detect a revision made by FDIC after the snapshot was taken.')
para('The format decision follows the workload. A supervisor may need only a certificate, a reporting date and total assets to size a queue. Parquet can retrieve those columns without decoding every balance-sheet field. Building the feature panel eventually requires many more fields and several joins, so the storage comparison alone cannot settle the engine choice. Section 4 measures that larger task directly.')
para('In a matched 88-quarter extract, quarterly Snappy files occupy 111.75 MiB versus 81.52 MiB with Zstandard. Storing the same records in one file reduces these figures to 109.51 and 80.95 MiB respectively. Quarterly files therefore buy independent recovery at a small space premium. These results support Zstandard for a compact derivative. They do not measure API transfer or the cost of recompressing the archived snapshot.',10)
head('P2  /  Coverage','The reporting population changes over time')
fig('dates = pd.to_datetime(coverage.index','Figure 2. Nominal reported assets and concentration in the largest one percent of reporters.')
para('The number of quarterly reporters fell from 17,930 in 1984Q1 to 4,313 in 2026Q2. A fixed percentage review list therefore translates into very different staffing requirements over time. A decline in reporters alone cannot identify a wave of failures because institutions also leave through consolidation.')
fig('quarter_dates =','Figure 3. Coverage of the quarterly financial panel.',maxh=162)
para('At the two endpoints, applying a nominal 3% ceiling to all reporters would yield 538 slots and 130 slots respectively, before eligibility checks. The same percentage therefore represents very different staffing commitments. An annual average can mask quarters in which a team would have to defer review. This is why the evaluation reports the busiest quarter as well as total alerts.')
para('The asset concentration plot raises a second question. Counting each certificate equally matches the objective of reaching as many distinct failing banks as possible. A team concerned with deposits exposed to failure would give larger institutions greater weight. Section 7 measures both outcomes so the consequences of that choice are visible.')
head('P2  /  Data quality','Availability varies by reporting regime')
fig('heat_fields =','Figure 4. Field availability and raw data quality over time.')
para('The audit identifies six physical schemas and fourteen fields with more than one observed physical type. A column containing only missing values in a quarter can arrive with Arrow null type. Casting each quarter before concatenation prevents inconsistent types from changing downstream behavior.')
para('P3ASSET is missing in 971,925 reports, or 57.76% of Financials. The timing pattern matters: a blank in an earlier reporting regime and an observed zero describe different states of knowledge. Preserve this distinction and fit any learned imputation on training rows.')
para('A completeness statistic alone can also miss a variable with no usable cross-sectional information. From 1984 through 1989, every one of 419,414 reports has a recorded RBCRWAJ of zero. Yet 406,395 of these reports show positive book equity. Risk-based capital and book equity are different measures, but a field that never varies cannot distinguish two banks in the same quarter. Its value may instead help a tree identify the reporting era.')
para('Appendix B7 tests the practical consequence by masking those early zeros and refitting the same 40-feature model on each training window. The original and recoded models reach 1,266 and 1,265 banks respectively. That small aggregate difference gives little operational reason to change the frozen policy. It also leaves open the substantive question of how an individual bank reported its regulatory capital. [S02, S16]')
foot('For prospective revision control, archive_vintage.py stores the verified source files, capture timestamps and per-file SHA-256 digests after ingestion. Later captures permit revision comparisons. The earliest capture cannot establish the content of a filing as published decades earlier.')
head('P2  /  Cohort construction','Which reports were actually at risk?')
tab('Reports and failures retained at each eligibility screen',['Population','Reports','Banks','Positive reports','Cases'],[[x[0],*map(fmt,x[1:])] for x in e['flow']],[2,1.1,.8,1.1,.7])
para('Link Financials to a unique first dated failure and an effective structural exit. Left joins preserve financial reports whose institution metadata are unavailable. The pipeline excludes reports at or after failure, reports after structural exit and quarters with incomplete follow-up.')
para('A second screen applies the assumed filing delay. It removes reports whose bank had already failed or exited by the decision date. Event coverage includes failures that produced positive reports even when no eligible warning was possible. This keeps an operational constraint visible in the denominator.')
foot('The final two lines differ by 9,418 reports. Appendix B3 documents the raw event register.')
para('Follow-up and filing availability remove observations for different reasons. Requiring a complete four-quarter outcome window reduces the panel from 1,681,336 to 1,663,807 reports. Classifying the excluded recent observations as survivors would create negatives whose outcome was still unknown. Waiting for labels to mature prevents this bias at the end of the series.')
para('The day-45 screen then removes 9,418 more reports, including 1,097 positive reports. Those filings could describe distress accurately even though the assumed review date arrived after the opportunity to act. Keeping such rows in a desk-level performance measure would reward alerts the supervisor could never use. The event-level analysis retains an explicit count of failures without an eligible opportunity.')
fig('# Which eligibility rule removes positive reports?','Figure 4a. Each exclusion rate uses the population immediately before that screen.',maxh=175)
head('P2  /  Cleaning decisions','Dropping incomplete records changes the question')
fig("fig, axes = figure('Which steps change",'Figure 5. Effect of exclusions on the eligible population.')
tab('Effect of alternative deletion rules in development',['Development deletion rule','Reports removed','Failures lost'],[[a,fmt(b),fmt(ca)] for a,b,ca in e['sensitivity']],[2.4,1,1])
para('Deleting observations with missing P3ASSET would eliminate 2,266 distinct development failures. Negative equity also carries information about impairment. Retain economically plausible distress values and convert invalid denominators or balances to missing before feature construction.')
foot('BCBS 239 motivates traceability. Little and Rubin motivate examining the selection effect of missingness. The case losses in this table measure that effect in the development panel. [S03, S04]')
para('The deletion rules represent different economic decisions. Requiring a successful Institutions join removes 5,702 development rows and costs zero cases under the reported measure. Removing negative equity eliminates 14,194 rows and loses 470 cases. A cleaning rule that drops relatively few rows can therefore remove a disproportionate amount of distress information. The case counts in the table are separate counterfactuals and may overlap.')
para('This comparison motivates retaining signed equity where the field is economically meaningful. Dividing by a nonpositive asset balance is a different problem: the resulting capital ratio lacks a usable scale. Treating the derived ratio as missing preserves the other information in that filing. The distinction matters downstream because both data cleaning and feature construction determine who can ever receive a warning.')
head('P2  /  Exploratory analysis','Distress is visible across several balance-sheet measures')
fig('fig, axes = plt.subplots(2, 2','Figure 6. Development-period distributions by four-quarter outcome.',maxh=280)
para('The distributions place many future failures in the low-capital and weak-profitability tails. Loan quality and deposit growth add different perspectives on the same institutions. Wide overlap matters operationally: a single ratio can screen banks for review, yet many apparently vulnerable reports will remain negative.')
para('These are descriptive comparisons among bank-quarter reports. Serially repeated reports from one failed bank contribute more than one observation. Differences across the distributions support candidate features without identifying causal effects.')
para('A supervisor reading the distributions would look for combinations of signals. Low equity leaves less room to absorb losses, while rising noncurrent loans suggest that the need to absorb losses may be growing. A bank can have one of these characteristics without failing within a year. The overlap in the plot therefore motivates a multivariable ranking and an explicit comparison against a single financial ratio. It does not establish the incremental value of either signal by itself. [S05, S06]')
para('The unit in these plots is a filing. A bank with four positive reports before one failure contributes four observations. This gives the model several opportunities to learn the approach to failure, but visually prominent clusters can include repeated observations of the same institutions. Section 6 counts each failure once when measuring supervisory reach.')
head('P2 to P4  /  Time alignment','Deterioration must be observable before the decision')
fig('positive_idx =','Figure 7. Financial conditions in the four reports preceding failure.')
para('Aligning reports by distance to failure reveals changes that a static cross-section can hide. An event-centered figure uses the future date to arrange observations for descriptive analysis. The production features instead move forward from each report and use only the bank’s available accounting history.')
para('The distinction is material for intervention. A last quarterly report can look clearly distressed and still arrive too late for review. The analysis reports both any detection and the subset with at least 90 days to act after assumed availability.')
foot('The four-quarter horizon follows the assignment. Day +45 approximates data availability. The 90-day lead criterion is a supervisory design choice. [S01–S03, S14]')
para('For example, if a bank closes 110 days after quarter-end, that report has a positive four-quarter label. At the assumed 45-day release delay, only 65 days remain. A correct alarm would count toward detection but would fall short of the 90-day lead measure. Reporting only the four-quarter label would conceal this difference.')
para('The availability sensitivity repeats the comparison on development data. At the same 3% cap, moving assumed release from 30 to 45 to 60 days reduces the number warned at least 90 days early from 1,054 to 1,023 to 997. Better filing timestamps could therefore change the operational conclusion even if the fitted risk scores stayed identical. [S03]')
ablation = development_table('group_ablation')
groups = list(dict.fromkeys(r['omitted_group'] for r in ablation if r['omitted_group']!='full'))
tab('Group removed from HGB40 at the same 3% quarterly cap',['Group','Folds with lower AP','Change in early cases (folds 1-4)'],[[g,str(sum(float(r['delta_ap'])<0 for r in ablation if r['omitted_group']==g))+' of 4',', '.join(f"{int(r['delta_early90']):+d}" for r in ablation if r['omitted_group']==g)] for g in groups],[1.7,1,1.8])
foot('Removing funding and liquidity raised fold-one AP by 0.004 yet cost seven timely detections. AP evaluates report rankings; a capacity-limited supervisor also values distinct banks reached early. The group comparisons use development outcomes only.')
head('P3  /  Query execution','Read fewer columns and materialize fewer rows')
fig('timing = benchmark_summary','Figure 8. Matched local engine timings for aggregation and joins.')
para('An aggregate projects three of 33 financial columns and filters positive assets and a date range at the scan. The lazy Polars plan exposes the scan projection and filter. A dimension join adds a keyed lookup and aggregation. Stable output keys and numerical agreement are checked before timing differences are interpreted.')
para('Sparse queries benefit from column pruning; joins and sorting can still require materialization and extra memory. The benchmark includes reading, constructing the query and collecting the small output. A warm-up precedes repeated measurements. OS filesystem caching is part of the environment.')
para('Projection reduces bytes read. Predicate pushdown can avoid reading portions of the file when its statistics rule them out. Neither operation removes the need to match certificates when the result combines financial and institution records. Checking the output after the join matters because a duplicated dimension key can multiply observations and still produce a plausible aggregate.')
para('Quarterly aggregation took 0.025, 0.043, 0.088 and 0.179 seconds at 1, 2, 4 and 8 copies, respectively (median of three trials). Input grew from 1.16 to 9.28 million rows while the number of quarterly groups stayed fixed. Counts and asset sums scaled with the copies. The full feature pipeline adds joins and rolling windows; its memory measurements appear on page 12.')
fig('# What changes when the lag query reads four columns?','Figure 8a. Column projection on a matched lag query. Points are medians of four trials per method.',maxh=125)
head('P3  /  Full-pipeline benchmark','Feature construction on one laptop')
tab('Full feature pipeline on matched inputs',['Input rows','pandas, s','Polars, s','pandas peak MiB','Polars peak MiB'],e['bench'])
fig("fig, axes = figure('Repeated full-pipeline",'Figure 9. Median and range of repeated measurements.')
para('On the largest workload, pandas required 37.58 seconds against 5.90 for Polars, about 6.37 times as long. Median process peak memory fell from 4,273 to 2,422 MiB. These measurements cover 1,663,807 eligible feature rows; they differ from the 1,682,616 records in raw storage.')
foot('Recorded on Windows with 31.6 GiB physical RAM and four Polars threads. Appendix B5 describes the timing boundaries.')
foot('Matched inputs, warm-up and repeated trials address variation in timing. Engine documentation explains projection and filtering. The measured speedup applies to this workload and machine. [S07, S08]')
thread_trials = development_table('thread_trials')
def thread_row(engine, threads):
    group = [row for row in thread_trials if row['engine']==engine and int(row['threads'])==threads]
    elapsed = [float(row['seconds']) for row in group]
    mem = [float(row['peak_rss_mib']) for row in group]
    return [f'{engine}, {threads}',f'{median(elapsed):.2f}',
            f'{min(elapsed):.2f} to {max(elapsed):.2f}',fmt(median(mem))]
tab('Matched comparison by compute-thread budget',['Engine, threads','Median s','Range s','Peak MiB'],
    [thread_row('Pandas',1),thread_row('Polars',1),thread_row('Polars',4)])
foot('Table 6 and Table 7 use separate timing runs. For four-thread Polars the medians were 5.90 and 4.46 seconds. Within Table 7, single-thread Polars was 3.46 times as fast as single-thread pandas; four-thread Polars was 2.39 times as fast as single-thread Polars. Each worker built and wrote the same table, with matching outputs. OS cache and concurrent work can affect timings.')
head('P3  /  Spark','Local parity establishes implementation agreement')
tab('Spark execution and agreement with local results',['Check','Measured result'],[['Spark deployment','Spark 3.5.8, local[2], Java 8.'],['Feature parity workload','1,663,807 keyed records and 48 features; zero mismatched rows under the implemented comparison.'],['Elapsed time','89.46 s for the recorded parity workload; reported startup 7.33 s.'],['Physical plan','Filtered Parquet scans, column projection, broadcast of a small dimension, and exchanges for grouped operations.']],[1,2.8])
para('Spark projects columns, broadcasts the small dimensions and exchanges rows by key before window calculations. Its driver, JVM and scheduling overhead matter at laptop scale. Compare peak memory with the budget remaining after the OS and concurrent jobs, and compare wall time with the required processing deadline.')
para('Agreement across engines is especially valuable for lagged features. A fast implementation can quietly compare a bank to its fourth previous row even when a quarter is missing. Both the bank identifier and the calendar offset have to agree. Matching the independently computed feature values at the bank-quarter level is a stronger engineering check than comparing only row counts or a grand mean.')
para('For a larger deployment, the first question would be which stage exceeds an operational deadline. Repeating a projected quarterly sum many times stresses file reads; adding filing vintages or loan-level detail can also increase join cardinality and memory pressure. The local evidence supports Polars for this bank-quarter panel. It supplies a reproducible baseline against which a proposed distributed system can be measured. [S07, S08]')
para('A separate full-pipeline experiment duplicated complete bank histories under distinct certificate keys and replicated their matching events and exits. Doubling feature rows from 1,158,226 to 2,316,452 raised median time from 2.38 to 7.30 seconds and median peak process memory from 1,822 to 3,569 MiB across three fresh processes per scale. The doubled job still fits the measured machine. A cluster decision requires a specified deadline or memory budget and a representative larger workload. The row replication preserves the original distribution of history lengths.',10)
lag = development_table('paired_lag')
largest = max(int(r['rows']) for r in lag)
def lag_median(method, field):
    return median(float(r[field]) for r in lag if int(r['rows'])==largest and r['method']==method)
stages = json.loads((root/'evidence/development/spark_lag_stages.json').read_bytes())['stages']
para(f"On {largest:,} development reports, reading four of 24 columns for the previous-quarter capital ratio cut median time from {lag_median('wide','seconds'):.3f} to {lag_median('projected','seconds'):.3f} seconds and peak working set from {lag_median('wide','peak_mib'):.0f} to {lag_median('projected','peak_mib'):.0f} MiB. Four alternating trials per method produced identical keyed outputs. A Spark window wrote {sum(r['shuffleWriteBytes'] for r in stages)/1e6:.1f} MB of shuffle and spilled {sum(r['diskBytesSpilled'] for r in stages)} bytes to disk. Local measurements do not identify a cluster crossover (McSherry et al., 2015).",10)
head('P4  /  Feature engineering','Every feature has a reporting clock')
fig("fig, (ax,) = figure('Which baseline signals",'Figure 10. Availability of core predictors before model imputation.',maxh=115)
para('Ten core ratios and changes cover size, capital, deposits, liquidity, lending, noncurrent loans, reserves, profitability and year-over-year growth. The 40-feature specification adds portfolio composition, funding, capital interactions and calendar-aligned changes. The 48-feature candidate adds eight four-quarter rolling statistics.')
para('Year-over-year changes join exactly four calendar quarters back by certificate. Rolling features require the current and three preceding calendar quarters. SimpleImputer and any learned selection are fitted inside training folds. Event dates and realized resolution losses are excluded from the predictor list.')
foot('Failing Banks, FDIC SCOR and UBPR motivate the financial mechanisms. Appendix B6 maps individual ratios to sources and limitations. [S02, S05, S06] Reporting revisions remain a limit on point-in-time claims.')
para('Truncation tests rebuilt the entire eligible history at four development dates after physically removing subsequent reports and events. The largest comparison covered 73 quarters and 1,019,688 bank-quarter rows. All 48 predictor columns matched exactly at every cutoff. The prefixes overlap. This tests computations against later rows in this snapshot; a superseded filing would require an archived vintage to reconstruct.',10)
tab('Extensions beyond the ten core predictors',['Group','Added','Example and reason'],[
['Funding and asset composition','12','Brokered deposits / deposits and nonaccrual loans / assets quantify funding and credit exposure.'],
['Reported margins and capital','3','NIM and regulatory ratios preserve reported profitability and capital information.'],
['Interaction','1','Capital ratio times brokered share captures joint capital and funding conditions.'],
['Calendar changes','14','Seven ratios or balances change over one and four quarters to track deterioration.'],
['Trailing summaries','8','Four-quarter dispersion and minima capture persistent fragility in the 48-feature set.']],[1.55,.55,3])
foot('The HGB40 pipeline fits median imputation with missingness indicators and then the classifier on each training window. Exact lags use dated filings. Later filing revisions require an original vintage to verify availability.')
head('P5  /  Validation design','Select on four expanding time windows')
foot('Model selection and threshold selection used the development folds. The model specification, review cap, and score threshold were fixed before evaluating filings from 2007Q1 to 2025Q2.')
fig('from supervision_models import UP_FOLDS','Figure 11. Training windows, label-maturation gaps and subsequent evaluation periods.')
para('Each training period ends early enough for its four-quarter labels to mature before validation begins. The four validation periods contain 908, 761, 23 and 12 banks with positive reports. One case in the smallest fold moves its event coverage by 8.3 percentage points.')
para('Candidates share the eligible population and review limit. The decision rule ranks the number of distinct failures reached first, then detections with at least 90 days of lead, pooled average precision and workload. This implements the supervisor’s preference for the number of institutions reached at a fixed capacity.')
foot('The first two windows cover the earlier failure wave. The later windows test the same comparison in quieter years. Extending training through time resembles repeated use of a growing archive. Four windows are a design choice. The last two contain 23 and 12 cases, so one additional bank changes event coverage by 4.3 and 8.3 percentage points. Pooling gives greater weight to the earlier failures. [S01, S09, S10]')
para('At the boundary, the last training filing needs a full year of outcomes. A December 2005 filing can be labelled using events through December 2006 before the first evaluation quarter in March 2007. A random split of adjacent filings could instead place several reports about the same impending failure on opposite sides of the split. The chronological gap addresses that timing problem. Out-of-sample here refers to the filing dates used for training. [S09]')
head('P5  /  Development selection','Why HGB with 40 predictors was selected')
tab('Candidate models at equal validation workload',['Candidate','Detected','≥90 days','Precision','Recall','AP'],[[r['model'],fmt(r['caught']),fmt(r['caught90']),percent(r['precision']),percent(r['recall']),f"{r['ap']:.3f}"] for r in rank],[1.55,1,1,1,1,.8])
para('All six policies use 20,615 review slots. HGB with 40 features detects 1,266 of 1,704 failed banks, 69 more than the ten-feature configuration and six more than tuned HGB with 48 features. The two larger HGB configurations produce the same 3,003 true-positive quarterly reports; their alerts reach different institutions.')
para('The tuned 48-feature configuration identifies one additional timely failure and L1 selection yields the highest pooled AP. The stated order of priorities selects HGB 40. Weighting and tree settings also vary across candidates, so the comparison estimates the performance of whole configurations.')
foot('The three-feature Spark MLlib logistic demonstration is reported separately in Appendix B7.')
foot('Petropoulos et al. motivate out-of-time comparisons. Carmona et al. motivate a boosted-tree candidate. The six-case development advantage is specific to this sample. [S09–S11]')
para("The controlled feature comparison also reveals turnover hidden by the totals. Moving from 10 to 40 inputs adds 119 previously missed banks but loses 65 previously detected banks. The net gain of 54 concerns matched estimator settings, whereas the 69-bank difference above compares complete configurations. Adding the final eight features gains 37 and loses 47. Omitting the earliest validation fold reverses the coverage ordering between 40 and 48 inputs. The preferred model reflects this supervisor's objective and the observed historical mix.")
para('A transparent distress benchmark provides a second reference point. At the same 20,615 reviews, the Texas-ratio proxy reaches 1,111 banks, including 832 early, against 1,266 and 1,023 for HGB40. In the last fold both reach eight of twelve failed banks. This narrows the claim: the additional complexity earns its place on pooled institutional coverage, with limited evidence of an advantage in the smallest window. [S16]')
sub('Model diagnostics and robustness')
curves = development_table('complexity')
at = lambda n: {r['period']: r for r in curves if int(r['rounds']) == n}
base, deeper = at(90), at(150)
rising = sum(float(deeper[k]['train_ap']) > float(v['train_ap']) for k,v in base.items())
falling = sum(float(deeper[k]['valid_ap']) < float(v['valid_ap']) for k,v in base.items())
para(f"Increasing boosting rounds from 90 to 150 raises training AP in {rising}/4 folds and reduces validation AP in {falling}/4. Appendix B7 shows each trajectory. The late folds contain only 23 and 12 failed banks. These diagnostics describe the frozen choice; the historical evaluation supplied no inputs.",10)
duration = development_table('forward_rounds')
def duration_total(policy, key):
    return sum(int(v[key]) for v in duration if v['policy']==policy)
fixed, adaptive = 'Fixed 90', 'Earlier-window choice'
weights = development_table('weight_queues')
def count_weight(model, key):
    return sum(int(row[key]) for row in weights if row['model']==model and row['policy']=='Cap')
para(f"Earlier-window selection chose 90 rounds three times. At {duration_total(fixed,'reviews'):,} reviews, balanced HGB detected {count_weight('balanced','caught')} banks ({count_weight('balanced','early')} early); removing class weights yielded {count_weight('unit','caught')} ({count_weight('unit','early')} early). Retain the weighted ranking. Class weighting also increased raw risk estimates in these matched fits (van den Goorbergh et al., 2022).",9.5)
head('P5  /  Operating threshold','When is a review worth its cost?')
para('Within each quarter, rank eligible banks by model score, break ties by ascending certificate, and keep at most the ceiling of 3% of the population. Search a minimum score on validation predictions. The main scenario uses a review-cost to avoidable-loss-fraction ratio of USD 10,000. The fitted cutoff is 0.1934203 on the classifier score scale.')
tab('Effect of the minimum score on validation',['Validation policy','Reviews','Banks caught','≥90 days','Precision'],[['Cap only','20,615','1,266','1,023','14.57%'],['Cap plus minimum score','14,138','1,264','1,019','21.16%']],[1.9,1,1,1,1])
para('The data supply FDIC resolution losses and the first fold supplies their positive-loss 95th percentile. The scenario supplies a 3% quarterly cap and a USD 10,000 ratio of review cost to avoidable loss share. Maximizing capped exposure captured minus that ratio per review selects 0.1934203 on development. Appendix B9 shows sensitivity. Its review-equivalent objective also permits tests without dollar inputs.')
para('The gate sacrifices two distinct detections on development to avoid 6,477 reviews. The loss proxy uses FDIC estimated resolution costs. Neither staff review cost nor the causal loss avoided by intervention is observed here. USD 10,000 is a scenario ratio, not a measured cost per false alarm.')
foot('Let c denote the cost of one review and a the fraction of a missed resolution loss a timely intervention might avoid. Then r = c/a. At the BLS May 2024 median wage of USD 43.46/hour, an assumed two staff-hours cost USD 86.92 in direct labor. An assumed avoidable share of 1% implies r = USD 8,692. At r = USD 10,000 the same hours imply a = 0.8692%. Hours and effectiveness are unmeasured. These contemporary wage scenarios illustrate the units and do not enter historical features or the fitted cutoff. FDIC resolution costs supply observed variation across failed banks. [S02, S12, S13]')
para('The cap limits workload in each quarter. A score floor allows staff to leave slots unused. Appendix B9 compares two cost objectives at the same ratio and cap. Each floor is chosen on earlier development windows and applied to the next window. One credits any eligible detection and the other credits a bank only after a warning at least 90 days ahead. Both use the same HGB scores. [S12]')
fig("fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)","Development calibration at 90 rounds. Points below the diagonal indicate that the mean score exceeds the observed failure fraction.",maxh=145)
worse = sum(float(v['brier']) > float(v['brier_prior']) for v in base.values())
probability = development_table('forward_calibration')
pools = {method:[float(row['brier']) for row in probability if row['scope']=='All eligible' and row['method']==method] for method in ['score90','sigmoid','past_rate']}
wins = lambda key: sum(a < b for a,b in zip(pools['sigmoid'],pools[key]))
para(f"Sigmoid calibration beat raw scores on Brier loss in {wins('score90')}/3 forward windows. With the same quarterly shortlist, a rolling intercept estimated on eight matured quarters implied 1,944, 23 and 40 positive reports against 1,478, 58 and 23 observed. The expanding sigmoid implied 1,618, 120 and 100. Retain it as a probability comparator: the rolling update overshoots in the first period and undershoots in the second. The operating floor 0.19342 stays on the original score scale (Malikkidou &amp; Strohbach, 2025; Saerens et al., 2002; scikit-learn developers, n.d.; Van Calster et al., 2016).",10)
head('P5  /  Evaluation','Most reviews remain false alarms')
tab('Historical performance under three review rules',['Policy','Reviews','Precision','Recall','AP','Detected','≥90d'],[[r['policy'],fmt(r['reviews']),percent(r['precision']),percent(r['recall']),f"{r['ap']:.3f}",fmt(r['caught']),fmt(r['caught90'])] for r in perf],[1.8,1,1,1,.7,1,.8])
fig('main, cap, simple =','Figure 12. Reviews and the confusion matrix of the primary operating policy.',maxh=178)
fig('# Use counts from the primary policy','Figure 13. Report decisions and distinct bank outcomes use separate denominators.',maxh=94)
para('If a bank has four positive quarterly reports and only the first is flagged, the confusion matrix counts three missed reports and the bank count records one detection. Among 549 failed banks, 33 received no warning and 32 received one less than 90 days ahead. Together, 65 lacked an early warning. Accuracy is 98.14%. A no-alert policy would reach 99.60% because only 1,857 of 467,590 eligible reports are positive.',10)
para('Period-specific results clarify the decline in precision. The selected policy flags 1,368 positive reports among 5,264 alerts in 2007–2012 (25.99%). In 2013–2025Q2 the numerator falls to 166 among 4,650 alerts (3.57%). Only 209 reports in that later eligible population are positive. Even perfect ranking at exactly 4,650 reviews could yield at most 4.49% precision. Relaxing the workload could raise precision, but the earlier 25.99% is arithmetically unattainable at that volume.')
para('There is also evidence about the ordering itself. In the later period HGB achieves AP of 0.303 against 0.047 for low capital, yet both reach 59 of 78 failed institutions at their respective operating rules. HGB reaches that count with 4,650 reviews against 8,302. The evidence supports a workload advantage here; it does not identify why the other 19 institutions escaped detection. [S11]')
head('P6  /  Conclusions','A useful ranking still requires a staffing decision')
sub('What would change at the supervisory desk?')
para('Relative to filling the entire 3% cap, a minimum score removes 4,146 reviews: 4,140 false alarms and six positive reports. The same number of failed banks is reached, with one fewer timely detection. Peak quarterly workload falls only from 262 to 257. Annual capacity planning and surge staffing therefore need separate evidence.')
sub('How much risk is covered?')
para('The selected list covers 93.99% of failed institutions by count, yet about 34.53% of measured deposit exposure and 64.64% of known resolution-loss exposure. Size and risk score serve different purposes. Large institutions outside the list may justify another supervisory process. Deposit or loss coverage does not measure dollars saved.')
sub('What transfers to Vietnam?')
para('The data architecture, effective-date joins, chronological folds and capacity comparison transfer. Domestic pilots need a definition for failure, intervention and compulsory transfer, historical filing and revision timestamps, stable institution identifiers and measured staff capacity. Calibration and performance require domestic outcomes. The US study cannot estimate the benefit of a Vietnamese intervention.')
para('A pilot should record first and repeat review times, the filing receipt date and the date of intervention. These records can ground a domestic review budget. [S12, S13]')
para('The out-of-sample evaluation supports using the ranking to allocate attention and retaining a separate assessment of institutions whose size makes a missed case especially consequential. A forward evaluation would lock the score rule and staffing cap before new filings arrive, then wait four quarters for outcomes. That would test whether the observed savings and lead times carry into a new period.')
para('For a Vietnamese pilot, set the quarterly cap from available examiner hours divided by measured hours per file, with separate first and repeat reviews. Record the filing receipt date and revision date alongside the effective reporting quarter. Before the first live prediction, agree which intervention counts as an event and how early staff must receive the alert. These records would let the desk assess policy transfer with local outcomes and report staffing costs in VND.',10)
para('<b>Q1.</b> Store each quarter in Parquet. Polars built 1.66 million feature rows on the laptop. Consider a cluster when a representative workload exceeds available RAM or the processing deadline.<br/><b>Q2.</b> Separate failures from other exits and join lags by calendar quarter. The audit found 32 banks with gaps between filings; using the previous row could assign the wrong lag.<br/><b>Q3.</b> The queue reached 516 of 549 failed banks, covering 34.53% of measured deposits at failed banks. A Vietnamese pilot needs local outcomes and a separate review of deposit exposure.',10)
fig('# Which measure of historical risk did the queue cover?','Figure 14. Coverage of the selected historical review queue, using three distinct denominators.',maxh=102)
entries=json.loads((root/'report/references.json').read_text(encoding='utf8'))
mid=(len(entries)+1)//2
for part,group in enumerate([entries[:mid],entries[mid:]],1):
    head('References','References' if part==1 else 'References (continued)')
    for item in group:
        title=escape(item['title'])
        publication=item['publication']
        if '<i>' not in publication:title='<i>'+title+'</i>'
        body=escape(item['author'].rstrip('.'))+'. ('+item['year']+'). '+title
        if not body.endswith(('!','?')):body+='.'
        if publication:body+=' '+publication+'.'
        url=item['url']
        if url:body+=' <link color="#274862" href="'+escape(url)+'">'+escape(url)+'</link>'
        style=ParagraphStyle('reference',fontName=serif,fontSize=9.5,leading=12,leftIndent=36,firstLineIndent=-36,splitLongWords=True)
        line=Paragraph(body,style)
        _,h=line.wrap(width,2000);y-=h
        if y<40:raise ValueError(f'References overflow on page {page}')
        line.drawOn(c,L,y);y-=5
dictionary=[]
for line in src(lookup('## Appendix · Dictionary')).splitlines():
    if line.startswith('| `'):
        dictionary.append([v.strip().strip('`') for v in line.strip('|').split('|')])
for idx,rows in enumerate([dictionary[:17],dictionary[17:]],1):
    head(f'Appendix B{idx}  /  Field dictionary','Financials fields and units' if idx==1 else 'Performance and credit-quality fields')
    tab('Financial field definitions and units',['Field','Description','Unit'],rows,[.95,2.6,1])
    foot('Amounts follow FDIC source units of thousands of USD. Dividing balances expressed in the same unit gives a dimensionless fraction. Reported percentages such as ROA retain their source units.')
head('Appendix B3  /  Event register','From source records to distinct failures')
tab('Source records and distinct bank failures',['Audit item','Observed count'],[['Failure and assistance entries','4,117'],['Records marked FAILURE','3,524'],['Records marked ASSISTANCE','593'],['FAILURE records without CERT','485'],['Repeated certificates with valid failure dates','3'],['Distinct first failures with valid CERT and date','3,036'],['First-failure certificates matched to Financials','2,841'],['First-failure certificates unmatched','195'],['Unmatched events before first report quarter','189']],[3,1])
para('An event without a usable identifier cannot be attached reliably to a quarterly report. Retain it in the source audit. Multiple records for a certificate are ordered by effective date and the first terminal failure defines its label. Assistance is retained in source totals and excluded from failure outcomes.')
sub('Which development reports can reach a reviewer?')
flow = {r['category']:int(r['reports']) for r in development_table('cohort_flow')}
coverage = sum(int(r['reports']) for r in development_table('filing_coverage'))
para(f"Of {flow['raw development reports']:,} bank-quarter reports, {flow['at risk at report date']:,} entered the at-risk panel. Another {flow['exited by decision']:,} exited by the assumed review date. Of the {flow['eligible on assumed decision date']:,} eligible reports, {flow['eligible: observed failure']:,} preceded a failure within four quarters.",11)
para(f"The OCC records the NationsBank of Delaware merger on March 31, 1999; the FDIC end date is April 1. Both exclude it from the May review. Across {coverage:,} reports in 2001-2005, the extract has no original filing versions or public-release timestamps. The bulk release schedule motivates day 45. Amendments leave historical values uncertain (Costello et al., 2019).",11)
head('Appendix B4  /  Panel diagnostics','Exits, missing dimensions and allowable extremes')
tab('Panel checks and treatment decisions',['Check','Observed result','Treatment'],[['No matching institution row','235 certificates, 10,996 reports','Preserve reports through a left join.'],['Inactive institutions without an end date','22 institutions','Keep the date missing.'],['Negative equity','15,659 raw reports','Allow a signed capital ratio.'],['Negative gross loans','32 raw reports','Invalidate the balance used in ratios.'],['Absolute ROA over 20%','5,554 raw reports','Keep observed extreme values and quantify their effect.'],['Duplicate bank-quarter keys','0','Require uniqueness before event joins.']],[1.5,1.4,1.9])
para('Requiring a subsequent financial report to confirm a negative would condition the cohort on survival. The pipeline instead uses follow-up in the events snapshot and checks dated exits. Source counts above use all reporting years. The counterfactual deletions on page 7 use development reports.')
tab('Cross-field flags and reporting gaps',['Check','Assessed','Excluded','Flagged'],
    [[row['check'],*[fmt(int(row[key])) for key in ('assessed','excluded','flagged')]]
     for row in development_table('quality_cross_checks')],[2.3,1,1,1])
foot('Balance checks exclude missing, nonfinite and invalid amounts. The gap check excludes banks with only one observed quarter. These flags support review; the panel keeps the original observations.')
sub('Why a reported zero deserves a separate check')
tab('Capital reporting by era in development',['Development era','Capital field','Reports','Zero','Zero with positive equity'],
    [[r['era'],r['field'],fmt(int(r['reports'])),fmt(int(r['zero'])),fmt(int(r['zero_positive_equity']))] for r in development_table('capital_regimes')])
foot('Every early RBCRWAJ entry is zero despite widely differing equity positions. Appendix B7 tests one recoding while preserving source records. A reporting regime can explain a pattern without identifying the correct treatment for each bank. [S02, S16]')
head('Appendix B5  /  Processing protocol','What each performance measurement includes')
tab('Timing and memory measurement protocol',['Component','Protocol'],[['Storage','Identical columns and result checks; full scan and a restricted-date workload on CSV and Snappy Parquet.'],['Aggregation and join','Matched quarter subsets; inspect key and numerical output agreement, projection and filters.'],['Full feature pipeline','Three trials at each scale; alternate engine order. Record process peak memory in MiB and elapsed wall time.'],['Hardware','31.6 GiB physical RAM, 22 logical CPUs, four Polars threads; OS cache left intact.'],['Spark','Local mode with two workers/threads configured as local[2]. Separate JVM startup and feature parity measurements.']],[1.2,3])
fig("fig, axes = figure('Repeated full-pipeline",'Figure B5. Timed effects of file selection, projection and filtering.',index=1,maxh=180)
tab('Storage layout on the same 88 quarters',['Codec','Layout','Files','MiB','Read, ms'],
    [[row['codec'],row['layout'],row['files'],f"{float(row['mib']):.2f}",f"{float(row['median_ms']):.3f}"]
     for row in development_table('layout_trials')],[1,1,1,1,1])
foot('The codec experiment times a projected asset-sum query for one quarter of the matched extract. Page 3 reports the separate CSV comparison.')
head('Appendix B6  /  Feature construction','Predictor definitions and temporal safeguards')
feature_lines = src(lookup('### Extended signals')).splitlines()
core_rows = [[v.strip() for v in line.strip('|').split('|')] for line in feature_lines if line.startswith('| ')][1:]
for row in core_rows:
    row[-1]=re.sub(r'S(\d+)',lambda m:citation_groups[int(m[1])].split('; ')[0],row[-1])
tab('Definitions of the ten core predictors',['Feature', 'Formula', 'Interpretation and limit', 'Sources'], core_rows, [1.1,1.25,2,1.65])
sub('Can later validation observations change the fitted pipeline?')
mutation = development_table('future_mutation')[0]
para(f"Across four folds no training outcome extended into validation. In fold one, changing capital, earnings and labels on {int(mutation['changed_validation_rows']):,} validation rows left the imputation statistics, L1 selection and scores on {int(mutation['control_rows']):,} unchanged controls identical.",10)
head('Appendix B7  /  Chronological validation','Fold sizes and independent implementation')
tab('Expanding validation windows and event counts',['Train through','Validate','Training rows','Validation rows','Cases'],e['fold_sizes'],[1,1.3,1.1,1.1,.7])
para('Each validation window follows its training window (Hyndman &amp; Athanasopoulos, 2021). Training starts in 1984Q1 and ends early enough for the last training label to mature. The final two validation periods have few failures. A pooled result weights the observed mix of regimes; it does not give each historical crisis equal influence.')
sub('Spark MLlib demonstration')
para('The logistic demonstration uses capital, ROA and log assets, 970,710 training rows and 148,170 validation rows. Spark reports area under PR of 0.01087 and ROC area of 0.75515. Spark PR area and scikit-learn average precision are computed differently. These figures describe a particular development split.')
sub('How much does HGB add at the same review budget?')
labels={'proxy':'Texas-ratio proxy','HGB40':'HGB40','HGB40_masked':'HGB40, masked early zeros'}
tab('Matched validation at the quarterly review cap',['Policy','Reviews','Banks','Early','Precision','Recall','AP'],
    [[labels[r['model']],fmt(int(r['reviews'])),fmt(int(r['caught'])),fmt(int(r['early90'])),percent(float(r['precision'])),percent(float(r['recall'])),f"{float(r['ap']):.3f}"] for r in development_table('distress_baseline') if r['group']=='all'],[2.2,1,1,.8,1,1,.8])
para('The ratio ranks noncurrent loans plus repossessed real estate against book equity plus reserves. Tangible common equity is unavailable. HGB40 reached 155 more banks and 191 more at least 90 days early. In the last fold both reached eight of twelve, and the proxy ranked higher on AP. Masking pre-1990 zero risk-capital entries cost one detection and one early warning in pooled validation. The historical evaluation retains the original policy.',9.7)
foot('Four development windows, day +45 eligibility and a 3% quarterly cap. Each success is counted once per bank. Precision and recall count reports. [S16]')
fig("from pathlib import Path\nimport pandas as pd\nimport matplotlib.pyplot as plt\nfrom IPython.display import display\n\ndiagnostic_dir", "Eligible training and validation AP by boosting rounds. The dotted line marks the frozen 90-round model.", maxh=135)
head('Appendix B8  /  Time slices','The same policy across two economic periods')
tab('Historical performance by reporting period',['Report quarters','Policy','Reviews','Precision','Recall','AP','Cases'],[[r['period'],r['policy'],fmt(r['reviews']),percent(r['precision']),percent(r['recall']),f"{r['ap']:.3f}",f"{r['caught']}/{r['events']}"] for r in e['slices']],[1.55,1.65,1,1,1,.8,.9])
para('Slice membership is based on report quarter. One bank can have positive reports in both slices, so adding distinct case counts across periods can double-count an institution. Both slices use predictions from the same locked model.')
para('At a fixed workload, the scarce positive reports in the later slice impose a ceiling on precision. Fewer reviews can raise precision. AP evaluates the complete ordering and remains the same for the two HGB thresholds inside each slice.')
para('In the later period the minimum score removed 3,652 reviews. Both rules reached 59 banks, while timely detections fell from 53 to 52. With 209 positive reports, even a perfect ordering could place at most 209 positives in 4,650 reviews (4.49%). Mechanisms behind individual failures require case-level evidence. [S11]')
sub('Review volume and early warnings by period')
for group_name in dict.fromkeys(r['period'] for r in e['slices']):
    para(group_name,9,bold,gap=2,align=0)
    for row in [r for r in e['slices'] if r['period']==group_name and r['policy'] in ('Cap alone','Cost gate and cap')]:
        y-=12
        c.setFont(serif,9);c.setFillColor(colors.black);c.drawString(L,y,row['policy'])
        c.setFillColor(colors.HexColor('#3c6577' if row['policy']=='Cap alone' else '#28765e'))
        length=row['reviews']/9000*205
        c.rect(L+94,y, length,6,stroke=0,fill=1)
        c.setFillColor(colors.black);c.drawString(L+94+length+4,y,fmt(row['reviews']))
        c.drawRightString(W-L,y,f"{row['caught90']} banks warned early")
    y-=8
foot('Figure B8. Bar length measures reviews on a common scale. Right-hand counts identify banks warned at least 90 days early. Both rules use the same HGB scores. Source: locked-policy evaluation. Layout informed by Henryy2510 (n.d.).')
head('Appendix B9  /  Decision arithmetic','Reconciling report errors and institutional coverage')
tab('Report-level classification errors and peak workload',['Policy','TP','FP','FN','TN','Peak / qtr'],[[r['policy'],fmt(r['tp']),fmt(r['fp']),fmt(r['fn']),fmt(r['tn']),fmt(r['peak'])] for r in perf],[1.9,1,1,1,1.3,1])
para('Precision = TP / (TP + FP). Recall = TP / (TP + FN). Accuracy = (TP + TN) / all eligible reports. Average precision sums the precision at successive score thresholds weighted by each increase in recall. A rank-independent reference is the positive share, about 0.40% in the eligible evaluation reports.')
para('The 323 missed positive reports count quarterly decisions. To assess missed banks or lost exposure, group reports by certificate and examine each bank\'s earliest warning. Repeated reports must not each carry the full resolution exposure.',10)
sub('How sensitive is the development decision to the review-cost ratio?')
with (root/'evidence/development_cost_sensitivity.csv').open(encoding='utf8') as f:
    alternatives = list(csv.DictReader(f))
tab('Sensitivity to the assumed cost ratio',['r, USD','Min. score','Reviews','Detected','≥90 days','Precision'],[[fmt(int(v['ratio_usd'])),f"{float(v['cutoff']):.4f}",fmt(int(v['reviews'])),v['caught'],v['caught90'],percent(float(v['precision']))] for v in alternatives])
foot('All five scenarios use the same HGB 40 out-of-fold predictions and quarterly cap. Each threshold maximizes the development objective at its stated price ratio. Differences measure sensitivity to assumptions. [S02, S12, S13]')
sub('Does rewarding earlier warnings improve the next window?')
forward_rows = development_table('early_threshold')
def forward_totals(policy):
    group = [row for row in forward_rows if row['policy']==policy]
    return [fmt(sum(int(row[key]) for row in group)) for key in ('reviews','fp','early90')] + [fmt(max(int(row['peak']) for row in group))]
tab('Forward comparison on three development windows',['Objective','Reviews','False alarms','Early banks','Peak / qtr'],
    [[label,*forward_totals(key)] for label,key in [('Cap only','Cap only'),('Any detection','Any detection (USD scenario)'),('Warn at least 90 days','90-day detection (USD scenario)')]], [1.9,1,1,1,1])
para('At the same USD 10,000 scenario ratio, the early rule removes 604 reviews and 601 false alerts relative to the any-detection rule. It gives up two early cases and leaves the peak unchanged. Compared with filling the cap it gives up 65 early cases. The three windows do not support replacing the primary rule for a supervisor prioritizing early coverage. Dollar scenarios use revised FDIC estimates with unknown original availability dates. The development notebook also reports review-equivalent weights that require no dollar inputs to set the threshold. [S12]',10)
head('Appendix B10  /  Reproducibility','From a clean checkout to the published results')
tab('Reproduction steps and expected evidence',['Step','Action and evidence'],[['1. Acquire','Install requirements.txt; run outputs/fdic_download.ipynb from the project root. Keep all raw FDIC files outside version control.'],['2. Prepare','Open outputs/FDIC_Supervisory_Backtest.ipynb with the same Python kernel. The manifest, duplicate checks and normalized panel establish denominators.'],['3. Measure','The matched local feature benchmark and Spark parity record are supplied as aggregate evidence. Repeat local timings with REMEASURE_FEATURE_BENCHMARK and the MLlib demonstration with RUN_SPARK.'],['4. Select','Run the six-candidate development comparison. Save the selected model specification, fitted artifact, cap, scenario cutoff and snapshot fingerprint.'],['5. Evaluate','The scoring cell computes bank-quarter predictions from the locked model and summarizes them for the full cohort and calendar slices. Check confusion totals against the eligible population.'],['6. Publish','The report renderer uses aggregate tables and figures embedded in the completed notebook. README explains how to add the final public GitHub URL.']],[1.05,3.4])
foot('Reproducibility boundary: API data can be revised. Machine timings, Java versions and parallel execution may differ across hosts. Use the same snapshot, policy parameters and package versions to reproduce the reported counts.')
sub('Implementation and attribution')
foot('<b>OpenAI Codex</b> assisted with code revisions, notebook and report editing, PDF generation, and reproducibility checks. These checks included recomputing predictions from the locked model and comparing them with the reported results.')
foot('The supplementary development cost analysis uses offsite review interviews to motivate review-time scenarios and CPI-U to express historical losses in 2024 dollars (Federal Deposit Insurance Corporation, Office of Inspector General, 2019; U.S. Bureau of Labor Statistics, 2025a).')
for entry in refs:
    if any(k in entry for k in ('[S14]','[S15]')):
        foot(reftext(re.sub(r'\*\*\[S\d+\]\*\* ', '', entry)))
assert page==30,page
c.save()
print(pdf)




