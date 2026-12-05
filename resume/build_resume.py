from pathlib import Path
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, TableStyle, KeepTogether
from xml.sax.saxutils import escape

OUT=Path(__file__).parent
NAME='Venkat Manoj'
CONTACT=[('+91 83176 46662','tel:+918317646662'),('venkatmanoj2007@gmail.com','mailto:venkatmanoj2007@gmail.com'),('LinkedIn','https://www.linkedin.com/in/manoj-venkat-559594398/'),('GitHub','https://github.com/Venkat-Manoj'),('Portfolio','https://venkat-manoj.github.io/')]
POSITION='Backend and Systems Engineering, Applied AI/ML, ML Systems'
SUMMARY='B.Tech Computer Science student building tested backend services, evaluated ML systems, and retrieval applications. Focused on transactional correctness, reproducible experiments, and measurable service behavior.'
PROJECTS=[
 ('ModelGate','Python, FastAPI, HTTPX, SQLite, Prometheus','https://github.com/Venkat-Manoj/ModelGate/tree/feature/modelgate-production-readiness','Built an OpenAI-style gateway with validation, bounded retries, circuit breaking, per-key limits and metadata-only logs; 33 offline tests passed. Deployment is unverified.'),
 ('LedgerForge','Java, Spring Boot, PostgreSQL, Kafka','https://github.com/Venkat-Manoj/LedgerForge/tree/feature/ledgerforge-initial','Built a transactional ledger prototype with idempotency, database invariants and an outbox; 3 API tests passed, while 6 Docker-backed integration tests were skipped.'),
 ('MiniServe','Python, FastAPI, PyTorch, Transformers','https://github.com/Venkat-Manoj/MiniServe/tree/feature/miniserve-initial','Built a local inference service with bounded batching and SSE output; 9 tests passed. One offline CUDA stream returned its first text event in 5.94 s.'),
 ('WeatherGPT','Python, PyTorch, scikit-learn, MLflow','https://github.com/Venkat-Manoj/venkat-manoj.github.io/tree/feature/weathergpt-multiseed-robustness/projects/WeatherGPT','Ran a five-seed rainfall study with temporal block-bootstrap intervals; HGB and LSTM F1 intervals overlap. Live forecasting and historical modeling remain separate.'),
 ('IP-SAKTI Sahayak','Python, hybrid retrieval, ChromaDB, FastAPI','https://github.com/Venkat-Manoj/venkat-manoj.github.io/tree/feature/ip-sakti-evaluation-ablation/projects/IP-SAKTI-Sahayak','Evaluated retrieval across nine official sources and 78 split-aware queries; held-out page Recall@5 was 0.7976. Educational research tool, not legal advice.'),
 ('Zepto Data & AI Capstone','Python, pandas, scikit-learn, MLflow','https://github.com/Venkat-Manoj/zepto-capstone/tree/main','Merged through PR #2. Added PCA/K-Means on 69 demo books and retained the separate Titanic coursework; catalogue data is not real retail data.'),
]
SKILLS='Languages: Python, Java, SQL; Backend: FastAPI, Spring Boot, REST, PostgreSQL, Redis, Kafka; AI/ML: PyTorch, scikit-learn, Transformers, MLflow, ChromaDB; Quality: pytest, JUnit, Git, Prometheus'

def add_hyperlink(paragraph,text,url):
    part=paragraph.part
    rid=part.relate_to(url,'http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink',is_external=True)
    hyperlink=OxmlElement('w:hyperlink'); hyperlink.set(qn('r:id'),rid)
    run=OxmlElement('w:r'); pr=OxmlElement('w:rPr')
    color=OxmlElement('w:color'); color.set(qn('w:val'),'145A86'); pr.append(color)
    underline=OxmlElement('w:u'); underline.set(qn('w:val'),'single'); pr.append(underline)
    run.append(pr); t=OxmlElement('w:t'); t.text=text; run.append(t); hyperlink.append(run)
    paragraph._p.append(hyperlink)

doc=Document(); sec=doc.sections[0]
sec.top_margin=Inches(.42); sec.bottom_margin=Inches(.42); sec.left_margin=Inches(.58); sec.right_margin=Inches(.58)
normal=doc.styles['Normal']; normal.font.name='Arial'; normal.font.size=Pt(9.5); normal.font.color.rgb=RGBColor(35,42,49)
normal.paragraph_format.space_after=Pt(2); normal.paragraph_format.line_spacing=1.0
for sname,size in [('Heading 1',11),('Heading 2',10)]:
 st=doc.styles[sname]; st.font.name='Arial'; st.font.size=Pt(size); st.font.bold=True; st.font.color.rgb=RGBColor(20,61,88); st.paragraph_format.space_before=Pt(5); st.paragraph_format.space_after=Pt(2); st.paragraph_format.keep_with_next=True
p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_after=Pt(1)
r=p.add_run(NAME); r.bold=True; r.font.name='Arial'; r.font.size=Pt(18); r.font.color.rgb=RGBColor(20,42,60)
p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_after=Pt(3); p.paragraph_format.keep_with_next=True
for i,(label,url) in enumerate(CONTACT):
 if i: p.add_run('   ,   ')
 add_hyperlink(p,label,url)
p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_after=Pt(3)
r=p.add_run(POSITION); r.bold=True; r.font.name='Arial'; r.font.size=Pt(9.5); r.font.color.rgb=RGBColor(20,61,88)
p=doc.add_paragraph(SUMMARY); p.paragraph_format.space_after=Pt(3)
doc.add_heading('Education',level=1)
p=doc.add_paragraph(); p.paragraph_format.tab_stops.add_tab_stop(Inches(7.3),WD_TAB_ALIGNMENT.RIGHT)
r=p.add_run('B.Tech, Computer Science and Engineering'); r.bold=True
p.add_run('\t2025-2029 expected')
p=doc.add_paragraph('CVR College of Engineering; First-year CGPA: 9.22/10'); p.paragraph_format.space_after=Pt(2)
doc.add_heading('Selected Projects',level=1)
for title,tech,url,desc in PROJECTS:
 p=doc.add_paragraph(); p.paragraph_format.keep_with_next=True; p.paragraph_format.space_after=Pt(0)
 r=p.add_run(title+'  '); r.bold=True; r.font.size=Pt(9.6)
 r=p.add_run('- '+tech+'  '); r.italic=True; r.font.size=Pt(9); r.font.color.rgb=RGBColor(70,78,86)
 add_hyperlink(p,'GitHub',url)
 p=doc.add_paragraph(); p.paragraph_format.left_indent=Inches(.13); p.paragraph_format.first_line_indent=Inches(-.13); p.paragraph_format.space_after=Pt(2)
 p.add_run('• '+desc)
doc.add_heading('Technical Skills',level=1)
p=doc.add_paragraph(SKILLS); p.paragraph_format.space_after=Pt(0)
doc.add_heading('Recognition',level=1)
doc.add_paragraph('NodeGrid AI, IEEE YESIST 2026 IC Track runner-up; idea originator and concept-development contributor in a four-member team.')
doc.save(OUT/'Venkat_Manoj_Resume.docx')

styles=getSampleStyleSheet()
base=ParagraphStyle('ResumeBody',parent=styles['BodyText'],fontName='Helvetica',fontSize=9.5,leading=11.2,textColor=colors.HexColor('#232a31'),spaceAfter=2)
name_style=ParagraphStyle('ResumeName',parent=base,fontName='Helvetica-Bold',fontSize=18,leading=20,alignment=TA_CENTER,textColor=colors.HexColor('#142a3c'),spaceAfter=1)
contact_style=ParagraphStyle('ResumeContact',parent=base,fontSize=9,leading=10,alignment=TA_CENTER,spaceAfter=3)
position_style=ParagraphStyle('ResumePosition',parent=base,fontName='Helvetica-Bold',fontSize=9.5,leading=11,alignment=TA_CENTER,textColor=colors.HexColor('#143d58'),spaceAfter=4)
section_style=ParagraphStyle('ResumeSection',parent=base,fontName='Helvetica-Bold',fontSize=10.7,leading=12,textColor=colors.HexColor('#143d58'),spaceBefore=4,spaceAfter=2,keepWithNext=True)
project_style=ParagraphStyle('ResumeProject',parent=base,fontSize=9.15,leading=10.7,leftIndent=9,firstLineIndent=-9,spaceAfter=2)
link=lambda label,url:f'<link href="{escape(url)}" color="#145A86"><u>{escape(label)}</u></link>'
story=[Paragraph(escape(NAME),name_style),Paragraph('   ,   '.join(link(label,url) for label,url in CONTACT),contact_style),Paragraph(escape(POSITION),position_style),Paragraph(escape(SUMMARY),base),Paragraph('EDUCATION',section_style)]
education=Table([[Paragraph('<b>B.Tech, Computer Science and Engineering</b><br/>CVR College of Engineering; First-year CGPA: 9.22/10',base),Paragraph('2025-2029 expected',ParagraphStyle('Date',parent=base,alignment=2))]],colWidths=[5.8*inch,1.64*inch])
education.setStyle(TableStyle([('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),0),('RIGHTPADDING',(0,0),(-1,-1),0),('TOPPADDING',(0,0),(-1,-1),0),('BOTTOMPADDING',(0,0),(-1,-1),0)]))
story += [education,Paragraph('SELECTED PROJECTS',section_style)]
for title,tech,url,desc in PROJECTS:
 story.append(KeepTogether([Paragraph(f'<b>{escape(title)}</b> <font color="#4a5158"><i>- {escape(tech)}</i></font>  {link("GitHub",url)}<br/>{escape(desc)}',project_style)]))
story += [Paragraph('TECHNICAL SKILLS',section_style),Paragraph(escape(SKILLS),base),Paragraph('RECOGNITION',section_style),Paragraph('NodeGrid AI, IEEE YESIST 2026 IC Track runner-up; idea originator and concept-development contributor in a four-member team.',base)]
pdf=SimpleDocTemplate(str(OUT/'Venkat_Manoj_Resume.pdf'),pagesize=letter,rightMargin=.58*inch,leftMargin=.58*inch,topMargin=.40*inch,bottomMargin=.40*inch,title='Venkat Manoj Resume',author='Venkat Manoj')
pdf.build(story)
print('Created DOCX and PDF')
