from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import cm
import csv
# Builds the 2-page PDF. Run from the repo folder:  python report/make_report.py
R='results/'
st=getSampleStyleSheet()
b=ParagraphStyle('b',parent=st['BodyText'],fontSize=9.2,leading=11.6,spaceAfter=3)
h=ParagraphStyle('h',parent=st['Heading2'],fontSize=11,spaceBefore=5,spaceAfter=2)
t=ParagraphStyle('t',parent=st['Title'],fontSize=14,spaceAfter=2)
s=ParagraphStyle('s',parent=b,alignment=1,fontSize=9)
P=lambda x,y=b:Paragraph(x,y)
el=[P('COM404 – CV-039: Counting Blood Cells by Segmentation',t),
P('Laith Faeq Khalil Ahmed Al-Marsoumi · Individual course project · December 2026',s),
P('1. Problem',h),
P('Counting red blood cells (RBC) and white blood cells (WBC) in blood-smear images by hand is slow and tiring. '
  'The goal is to count both cell types automatically with classical computer vision (colour segmentation, '
  'connected components and area rules, no deep learning) and to measure how close the counts are to expert annotations.'),
P('2. Data and source',h),
P('BCCD Dataset (Shenggan, MIT licence, <u>https://github.com/Shenggan/BCCD_Dataset</u>): 364 stained smear images of '
  '640×480 pixels with XML bounding boxes (4155 RBC, 372 WBC, 361 platelets). The number of boxes per class is the '
  'ground-truth count and the WBC boxes are used for IoU. The official split was used: train 205, val 87, test 72 images. '
  'All parameters were chosen on the train split only; the test split was used once for the final numbers.'),
P('3. Method',h),
P('<b>(1) Colour clustering.</b> After a 5×5 Gaussian blur the image is converted to HSV and every pixel is clustered with '
  'k-means (k=3) on its Saturation and Value. Sorting clusters by saturation gives background (lowest), red cells (middle) '
  'and the purple-stained WBC nucleus (highest). Hue is left out because it is unstable for the pale, low-saturation pixels. '
  '<b>(2) WBC.</b> Nucleus mask → opening 3×3 → closing 25×25 to join the nucleus lobes → connected components; blobs ≥3500 px '
  'are WBCs and their box is enlarged by 20 px to cover the cytoplasm. '
  '<b>(3) RBC.</b> Red-cell mask minus the WBC boxes → hole filling (pale cell centres) → opening 7×7 → connected components; '
  'blobs &lt;3000 px are dropped. <b>Area rule:</b> a blob of area A contains max(1, round(A/12000)) cells, which splits '
  'touching cells. The four constants were found by grid search on train (lowest MAE). '
  '<b>(4) Evaluation.</b> Mean absolute error (MAE) between predicted count and number of boxes; predicted WBC boxes are matched '
  'greedily to true boxes by IoU. As a reference, a baseline that always predicts the train mean (12 RBC) is reported.'),
P('4. Numeric results',h)]
rows=list(csv.DictReader(open(R+'summary.csv')))
data=[['Split','Imgs','RBC MAE','Baseline\nMAE','RBC\ncorr','RBC rel.\nerror','WBC MAE','WBC\nexact','WBC\nmean IoU','IoU≥0.5']]
for r in rows:
    data.append([r['split'],r['images'],r['rbc_MAE'],r['rbc_baseline_MAE'],r['rbc_corr'],r['rbc_rel_error_%']+'%',r['wbc_MAE'],r['wbc_exact_%']+'%',r['wbc_mean_IoU'],r['wbc_IoU>=0.5_%']+'%'])
tb=Table(data,repeatRows=1)
tb.setStyle(TableStyle([('FONTSIZE',(0,0),(-1,-1),8),('GRID',(0,0),(-1,-1),0.4,colors.grey),
 ('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e8e8f0')),('BACKGROUND',(0,3),(-1,3),colors.HexColor('#fff4d6')),
 ('FONTNAME',(0,3),(-1,3),'Helvetica-Bold'),('ALIGN',(1,0),(-1,-1),'CENTER'),('VALIGN',(0,0),(-1,-1),'MIDDLE')]))
el+=[tb,Spacer(1,3),P('Table 1. Counting results on every split (test row highlighted). Mean true RBC per test image = 11.18, mean predicted = 11.14.',s)]
img=Image(R+'figures/test_rbc_scatter_wbc_iou.png',width=15*cm,height=15*cm*3.8/9)
el+=[img,P('Figure 1. Test split: predicted vs annotated RBC count (left) and IoU of every true WBC with its matched prediction (right).',s)]
el+=[P('5. Analysis',h),
P('<b>WBC detection is reliable.</b> The nucleus is by far the most saturated region, so one k-means cluster isolates it. On the 72 '
  'test images the WBC count is exact in 68 (MAE 0.056), every annotated WBC is found with IoU ≥ 0.5 and the mean IoU is 0.81. '
  'All four count errors are detections in images with no WBC box; checking them by eye shows a real white cell in each, so they are missing annotations rather than false positives.'),
P('<b>RBC counting is only approximate.</b> The test MAE is 3.10 cells per image (27.7 % of all cells) and the mean count is almost '
  'right (11.14 vs 11.18), but this is not better than the mean baseline (3.15) and the per-image correlation is weak (0.13). '
  'The overlays (Figure 2) explain why. First, cells overlap heavily, so one blob can hold several cells and the area rule '
  'under- or over-counts. Second, and more important, the annotations are incomplete: on the test images about 40 % of the pixels '
  'segmented as red cells lie outside every annotated box, some cells have two boxes, and two test images have no RBC boxes at all. '
  'The MAE therefore mixes method error with annotation error, and the area constant of 12000 px (larger than the 8170 px of an '
  'average annotated disc) partly compensates for the unlabelled cells.')]
ov=Image(R+'overlays/BloodImage_00011.jpg',width=8.2*cm,height=8.2*cm*480/640)
ov2=Image(R+'overlays/BloodImage_00007.jpg',width=8.2*cm,height=8.2*cm*480/640)
el+=[Table([[ov,ov2]]),P('Figure 2. Test overlays. Red = detected RBC regions with the number of cells counted in each, yellow = annotated RBC boxes, '
  'green = true WBC box, blue = predicted WBC box. Unlabelled cells and duplicate boxes are visible.',s)]
el+=[P('6. Limitations',h),
P('The area constants depend on the magnification and staining of this dataset and must be re-tuned for other microscopes. '
  'The area rule cannot separate strongly overlapping cells; a distance-transform watershed would be the next step. Cells cut by '
  'the image border are ignored although the annotations count them. Platelets are not counted, only one small dataset is tested, '
  'and the noisy ground truth limits how well the RBC error can be measured.'),
P('7. Sources and AI statement',h),
P('Data: BCCD Dataset by Shenggan (MIT licence). Libraries: OpenCV, NumPy, Matplotlib. No code was copied from other projects. '
  '<b>AI tools were used</b>: Claude (Anthropic) helped write and comment the code, run the experiments and draft the README and '
  'this report. All numbers come from running the code in the repository, and the student reviewed and can explain every line.')]
doc=SimpleDocTemplate('report/COM404-CV039-report.pdf',pagesize=A4,leftMargin=1.6*cm,rightMargin=1.6*cm,topMargin=1.3*cm,bottomMargin=1.3*cm,
  title='COM404 CV-039 Counting blood cells by segmentation',author='Laith Faeq Khalil Ahmed Al-Marsoumi')
doc.build(el)
