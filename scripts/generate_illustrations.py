"""Generate original, deterministic technical PNG illustrations for the course.

Optional dependency: Pillow. No network, model downloads, or measured results.
Run from any directory: python scripts/generate_illustrations.py
"""
from pathlib import Path
from math import atan2, cos, sin, pi
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'assets'
W, H = 1500, 780
NAVY='#102039'; INK='#172B46'; MUTED='#52647A'; TEAL='#007E80'; BLUE='#315FCD'; GOLD='#B76812'; GREEN='#327454'; RED='#B44D45'; BG='#F4F7FA'; WHITE='#FFFFFF'; LINE='#D4DFEA'; LIGHTBLUE='#E8EFFC'; LIGHTTEAL='#E0F3F0'; LIGHTGOLD='#FFF0DA'; LIGHTRED='#FBEAE6'; SLATE='#61748B'
PALETTE=[BLUE,TEAL,GOLD,GREEN,RED]
LIGHT=[LIGHTBLUE,LIGHTTEAL,LIGHTGOLD,'#E8F4E9',LIGHTRED]


def font(size, bold=False, mono=False):
    candidates = ([r'C:\Windows\Fonts\consola.ttf','DejaVuSansMono.ttf'] if mono else
                  [r'C:\Windows\Fonts\segoeuib.ttf' if bold else r'C:\Windows\Fonts\segoeui.ttf',
                   'DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'])
    for name in candidates:
        try: return ImageFont.truetype(name,size)
        except OSError: pass
    return ImageFont.load_default(size=size)


def text(d, xy, value, size=25, color=INK, bold=False, mono=False, anchor=None):
    d.text(xy,value,font=font(size,bold,mono),fill=color,anchor=anchor)


def wrap(d, value, width, size=25, bold=False, mono=False):
    f=font(size,bold,mono); lines=[]
    for para in value.split('\n'):
        s=''
        for word in para.split():
            candidate=(s+' '+word).strip()
            if s and d.textlength(candidate,font=f)>width:
                lines.append(s);s=word
            else:s=candidate
        lines.append(s)
    return lines


def block(d, box, value, size=25, color=MUTED, bold=False, mono=False, align='left'):
    x,y,w,h=box
    while size>15:
        ls=wrap(d,value,w,size,bold,mono); step=round(size*1.32)
        if len(ls)*step<=h and all(d.textlength(s,font=font(size,bold,mono)) <= w+1 for s in ls):break
        size-=1
    for i,line in enumerate(ls):
        text(d,(x+w/2 if align=='center' else x,y+i*step),line,size,color,bold,mono,'mt' if align=='center' else None)


def rect(d, box, fill=WHITE, outline=LINE, radius=18, stroke=2):
    x,y,w,h=box;d.rounded_rectangle((x,y,x+w,y+h),radius,fill=fill,outline=outline,width=stroke)


def arrow(d,a,b,c=SLATE,width=4):
    d.line((a,b),fill=c,width=width);t=atan2(b[1]-a[1],b[0]-a[0]); length=15
    d.polygon([b,(b[0]-length*cos(t-.52),b[1]-length*sin(t-.52)),(b[0]-length*cos(t+.52),b[1]-length*sin(t+.52))],fill=c)


def frame(title, category, subtitle):
    im=Image.new('RGB',(W,H),BG);d=ImageDraw.Draw(im)
    d.rectangle((0,0,W,10),fill=TEAL)
    text(d,(54,30),category.upper(),20,TEAL,True)
    text(d,(54,64),title,43,INK,True)
    block(d,(55,124,1390,64),subtitle,25,MUTED)
    d.line((55,204,1445,204),fill=LINE,width=2)
    d.line((55,726,1445,726),fill=LINE,width=2)
    text(d,(55,740),'HPC TUTORIAL  /  Khashayar Ghorab',18,MUTED,True)
    return im,d


def save(im, name):
    path=OUT / (name+'.png');path.parent.mkdir(parents=True,exist_ok=True)
    im.save(path,optimize=True);print(path.relative_to(ROOT))


def card(d, box, title, body, color=BLUE, tint=LIGHTBLUE, marker=None):
    x,y,w,h=box;rect(d,box,WHITE,LINE)
    d.rounded_rectangle((x+16,y+18,x+25,y+h-18),4,fill=color)
    if marker:
        rect(d,(x+38,y+22,52,43),tint,None,radius=9);text(d,(x+64,y+43),marker,23,color,True,anchor='mm'); start=x+104
    else:start=x+42
    block(d,(start,y+20,x+w-22-start,68),title,31,INK,True)
    block(d,(x+42,y+94,w-65,h-108),body,25,MUTED)


def flow(name,title,category,subtitle,items,note):
    im,d=frame(title,category,subtitle);n=len(items); gap=30; width=(1390-(n-1)*gap)//n; y=290; height=285
    for i,(label,desc) in enumerate(items):
        x=55+i*(width+gap);c=PALETTE[i%5];t=LIGHT[i%5];rect(d,(x,y,width,height),WHITE,LINE)
        rect(d,(x+18,y+18,50,42),t,None,10);text(d,(x+43,y+39),str(i+1),24,c,True,anchor='mm')
        block(d,(x+20,y+78,width-40,82),label,31,INK,True,align='center')
        block(d,(x+17,y+166,width-34,105),desc,25,MUTED,align='center')
        if i<n-1:arrow(d,(x+width+3,y+height/2),(x+width+gap-4,y+height/2))
    rect(d,(55,628,1390,66),LIGHTTEAL,None,13);block(d,(75,640,1350,43),note,25,TEAL,True)
    save(im,name)


def quadrants(name,title,category,subtitle,items,note):
    im,d=frame(title,category,subtitle)
    for i,(label,desc) in enumerate(items):
        x=55+(i%2)*708;y=231+(i//2)*188
        card(d,(x,y,681,165),label,desc,PALETTE[i],LIGHT[i],str(i+1))
    rect(d,(55,620,1390,74),LIGHTTEAL,None,13);block(d,(75,634,1350,52),note,24,TEAL,True)
    save(im,name)


def terminal(name,title,category,subtitle,commands,labels,note):
    im,d=frame(title,category,subtitle)
    rect(d,(55,233,855,379),NAVY,None,17)
    d.rounded_rectangle((55,233,910,285),15,fill='#263A55')
    for i,c in enumerate(['#E97F75','#EDD07A','#6AD2B2']):d.ellipse((75+i*25,251,87+i*25,263),fill=c)
    text(d,(159,246),'Example terminal session (illustrative)',22,'#E6EFF9',True)
    for i,line in enumerate(commands):
        text(d,(83,310+i*39),line,25,'#81E6D1' if line.startswith('$') else '#CCD8E8',mono=True)
    for i,(label,desc) in enumerate(labels):
        y=234+i*122;rect(d,(942,y,503,109),WHITE,LINE,13)
        text(d,(962,y+11),label,24,PALETTE[i%5],True)
        block(d,(962,y+44,459,58),desc,22,MUTED)
    rect(d,(55,634,1390,60),LIGHTTEAL,None,13);block(d,(75,645,1350,40),note,24,TEAL,True)
    save(im,name)


def banner():
    im=Image.new('RGB',(W,410),NAVY);d=ImageDraw.Draw(im)
    d.rectangle((0,0,12,410),fill='#55D7C8')
    text(d,(60,36),'HPC TUTORIAL',25,'#77DCD0',True)
    text(d,(56,84),'High-performance',58,WHITE,True)
    text(d,(56,158),'computing for AI',58,WHITE,True)
    block(d,(62,250,760,95),'Linux  /  Slurm  /  LLM fine-tuning  /  GRPO  /  Deployment',27,'#C4D9EE')
    text(d,(62,365),'Khashayar Ghorab',24,'#DCE8F6',True)
    # Original schematic: compute fabric, GPU and model token sequence.
    for r in range(3):
        for c in range(3):
            x=1035+c*116;y=55+r*103
            if c<2:d.line((x+84,y+37,x+116,y+37),fill='#4B6D88',width=3)
            if r<2:d.line((x+35,y+75,x+35,y+103),fill='#4B6D88',width=3)
            rect(d,(x,y,86,76),'#213C56','#578AA5',12)
            for j in range(3):d.rounded_rectangle((x+16,y+15+j*17,x+70,y+25+j*17),4,fill='#65D6C5' if (r+c+j)%3==0 else '#8DAAC2')
    save(im,'banner')


def hpc_architecture():
    im,d=frame('Inside an HPC cluster','HPC fundamentals','The login node is the entry point; the scheduler assigns resources for actual computation.')
    for box,label,detail,c in [((55,327,240,160),'Workstation','SSH / terminal',BLUE),((350,327,240,160),'Login node','Edit and submit',TEAL),((645,327,240,160),'Slurm','Queue and allocate',GOLD),((1080,230,365,130),'CPU compute node','Data prep, CPU jobs',BLUE),((1080,450,365,130),'GPU compute node','Training, inference',TEAL)]:
        x,y,w,h=box;rect(d,box,WHITE,LINE);d.rectangle((x+14,y+14,x+w-14,y+20),fill=c);block(d,(x+18,y+35,w-36,58),label,30,INK,True,align='center');block(d,(x+14,y+103,w-28,42),detail,22,MUTED,align='center')
    for a,b in [((295,407),(350,407)),((590,407),(645,407)),((885,407),(975,407)),((975,407),(975,295)),((975,295),(1080,295)),((975,407),(975,515)),((975,515),(1080,515))]:arrow(d,a,b)
    rect(d,(350,624,1095,62),LIGHTTEAL,None,10);text(d,(897,655),'Shared storage  •  Code, authorized datasets, final artifacts',26,TEAL,True,anchor='mm')
    for x,y in [(470,487),(1263,580)]:arrow(d,(x,y),(x,624),TEAL,3)
    d.line((1445,295,1472,295,1472,656,1445,656),fill=TEAL,width=3)
    save(im,'hpc/cluster-architecture')


def core_comparison():
    im,d=frame('CPU versus GPU','HPC fundamentals','Schematic: CPU cores favor general-purpose work; GPUs expose many parallel execution units.')
    for x,label,detail,color,tint,count,cols in [(70,'CPU','Fewer, complex cores\nBranching, OS, data preparation',BLUE,LIGHTBLUE,8,4),(770,'GPU','Many small parallel execution units\nMatrix operations, model training',TEAL,LIGHTTEAL,72,12)]:
        rect(d,(x,236,660,450),WHITE,LINE);text(d,(x+30,255),label,36,color,True)
        block(d,(x+31,315,598,80),detail,25,MUTED)
        rows=(count+cols-1)//cols;gap=9;cw=(586-(cols-1)*gap)//cols;ch=min(76,(227-(rows-1)*gap)//rows)
        for i in range(count):
            xx=x+35+(i%cols)*(cw+gap);yy=421+(i//cols)*(ch+gap);rect(d,(xx,yy,cw,ch),tint,color,6,2)
    save(im,'gpu/cpu-vs-gpu')


def memory():
    im,d=frame('GPU memory: weights are only the start','HPC fundamentals','Example weight storage uses 16-bit numbers: parameters × 2 bytes. Other training costs depend on the workload.')
    rect(d,(55,232,760,460),WHITE,LINE);text(d,(81,252),'16-bit model weights only',29,INK,True)
    for y,label,num,c in [(338,'0.5B parameters',1,BLUE),(466,'3B parameters',6,TEAL)]:
        text(d,(85,y),label,25,INK,True);rect(d,(85,y+40,620*num/6,48),c,None,8);text(d,(90+620*num/6,y+64),f'{num} GB',24,c,True,anchor='lm')
    text(d,(85,624),'Decimal GB; excludes overhead.',23,MUTED)
    rect(d,(843,232,602,460),WHITE,LINE);text(d,(865,252),'Additional training memory',28,INK,True)
    for i,(label,desc) in enumerate([('Activations','Intermediate tensors'),('Gradients','Updates for trainable parameters'),('Optimizer states','Buffers for the optimizer'),('Runtime overhead','Temporary buffers and cache')]):
        y=319+i*80;rect(d,(866,y,16,56),PALETTE[i],None,5);text(d,(898,y),label,25,INK,True);text(d,(898,y+32),desc,21,MUTED)
    save(im,'gpu/memory-budget')


def chunk_overlap():
    im,d=frame('Overlapping chunks preserve context','Dataset construction','The same source span can occur in adjacent chunks. Keep source groups together when splitting a dataset.')
    x0=125;dx=112; tokens=['A','B','C','D','E','F','G','H','I','J','K']; colors=[BLUE,TEAL,GOLD]
    text(d,(55,240),'Source text (abstract spans)',26,INK,True)
    for i,t in enumerate(tokens):rect(d,(x0+i*dx,284,99,62),WHITE,LINE,8);text(d,(x0+i*dx+49,315),t,28,INK,True,anchor='mm')
    for row,(start,end) in enumerate([(0,5),(3,8),(6,11)]):
        y=380+row*86;c=colors[row];text(d,(56,y+23),f'C{row+1}',22,c,True,anchor='lm')
        for i in range(start,end):rect(d,(x0+i*dx,y,99,56),LIGHT[row],c,8,2);text(d,(x0+i*dx+49,y+28),tokens[i],23,c,True,anchor='mm')
    rect(d,(55,654,1390,43),LIGHTTEAL,None,8);text(d,(750,675),'Example: chunks of five spans, overlap of two; real script estimates tokens from characters.',22,TEAL,True,anchor='mm')
    save(im,'data/chunk-overlap')


def lora():
    im,d=frame('LoRA: train a low-rank update','LLM training','The base weight matrix is frozen; two smaller trainable matrices approximate the update.')
    def matrix(x,y,cols,rows,cell,color,tint,label):
        for r in range(rows):
            for c in range(cols):d.rectangle((x+c*cell,y+r*cell,x+(c+1)*cell-3,y+(r+1)*cell-3),fill=tint,outline=color,width=2)
        block(d,(x,y+rows*cell+13,cols*cell,72),label,24,color,True,align='center')
    matrix(115,300,6,6,46,BLUE,LIGHTBLUE,'Frozen W');text(d,(442,407),'+',54,INK,True,anchor='mm')
    matrix(522,300,2,6,46,TEAL,LIGHTTEAL,'B');text(d,(652,405),'×',44,INK,True,anchor='mm');matrix(707,390,6,2,46,TEAL,LIGHTTEAL,'A')
    text(d,(1014,406),'=',52,INK,True,anchor='mm');matrix(1090,300,6,6,46,GREEN,'#E8F4E9','Effective W')
    rect(d,(55,650,1390,48),LIGHTTEAL,None,9);text(d,(750,674),'W effective = W + (alpha / rank) × BA     •     Dimensions are illustrative',24,TEAL,True,anchor='mm')
    save(im,'training/lora')


def mask():
    im,d=frame('Completion-only loss in SFT','Supervised fine-tuning','A chat template converts messages into tokens. The context is visible, but only target completion tokens contribute to loss.')
    x=72;y=300; groups=[('System','Schema instructions',330,SLATE,'#E8EDF2'),('User','Hazard + context',380,BLUE,LIGHTBLUE),('Assistant','Target JSON',640,TEAL,LIGHTTEAL)]
    for label,desc,w,c,t in groups:
        rect(d,(x,y,w-15,179),WHITE,LINE);text(d,(x+18,y+18),label,31,c,True);block(d,(x+18,y+70,w-55,88),desc,25,MUTED)
        d.rectangle((x,y+205,x+w-15,y+270),fill=t,outline=c,width=2);text(d,(x+(w-15)/2,y+237),'Masked loss' if label!='Assistant' else 'Training loss',25,c,True,anchor='mm');x+=w
    block(d,(72,623,1370,70),'The model attends to the prompt during training; masking loss does not remove prompt context.',27,INK,True)
    save(im,'training/sft-loss-mask')


def grpo():
    im,d=frame('GRPO compares completions within a group','Reinforcement learning','One prompt produces a group of sampled completions. Reward functions score each response before a policy update.')
    card(d,(55,345,280,198),'Prompt','One structured fictional case',BLUE,LIGHTBLUE)
    for i,(label,score,c) in enumerate([('Exact labels',4.2,GREEN),('One-level miss',3.2,TEAL),('Valid but distant',0.2,GOLD),('Invalid JSON',0,RED)]):
        y=230+i*118;arrow(d,(335,444),(412,y+44),SLATE,3);rect(d,(412,y,508,98),WHITE,LINE,12);text(d,(430,y+12),label,26,INK,True);text(d,(892,y+50),f'{score:.1f}',33,c,True,anchor='rm');d.rounded_rectangle((430,y+65,430+max(4,355*score/4.2),y+82),7,fill=c);arrow(d,(920,y+49),(1010,444),SLATE,3)
    card(d,(1010,345,435,198),'Relative rewards','Normalize within the group; update the policy',TEAL,LIGHTTEAL)
    text(d,(750,698),'Illustrative scores from the tutorial reward function; not measured model performance.',22,MUTED,anchor='mm')
    save(im,'training/grpo-group')


def confusion():
    im,d=frame('Confusion matrix includes invalid output','Evaluation','Rows are observed labels; columns are model predictions. The extra column makes invalid and missing output visible.')
    vals=[[3,1,0,0,0,1],[0,4,0,0,0,1],[0,1,3,0,0,1],[0,0,1,3,0,1],[0,0,0,0,4,1]]
    labels=['V. low','Low','Medium','High','V. high','Invalid'];x0=260;y0=286;cw=109;ch=77
    for c,label in enumerate(labels):text(d,(x0+c*cw+cw/2,y0-20),label,21,INK,True,anchor='ms')
    for r,row in enumerate(vals):
        text(d,(x0-15,y0+r*ch+ch/2),labels[r],22,INK,True,anchor='rm')
        for c,val in enumerate(row):
            fill=('#E5EDF8','#C9D9F8','#A4BDEB','#6D96DE','#315FCD')[val];rect(d,(x0+c*cw,y0+r*ch,cw-4,ch-4),fill,WHITE,4);text(d,(x0+c*cw+(cw-4)/2,y0+r*ch+(ch-4)/2),str(val),29,WHITE if val>=3 else INK,True,anchor='mm')
    rect(d,(965,255,480,415),WHITE,LINE);text(d,(995,280),'Illustrative example',29,INK,True)
    for i,(label,v) in enumerate([('Expected records','25'),('Correct labels','17 / 25'),('Invalid / missing','5 / 25')]):text(d,(995,351+i*83),label,23,MUTED);text(d,(1416,351+i*83),v,28,TEAL,True,anchor='ra')
    text(d,(995,624),'Not empirical model results.',21,MUTED,True)
    save(im,'evaluation/confusion-matrix')


def parallelism():
    im,d=frame('Data versus model parallelism','Advanced concepts','Conceptual comparison; the course scripts currently use one GPU and one process.')
    for x,label,desc,col in [(55,'Data parallelism','Replicate the model across devices; each processes a different mini-batch.',BLUE),(765,'Model parallelism','Partition model components across devices; activations or tensors cross boundaries.',TEAL)]:
        rect(d,(x,232,680,460),WHITE,LINE);text(d,(x+26,253),label,32,col,True);block(d,(x+26,305,628,80),desc,24,MUTED)
        for j in range(2):
            xx=x+42+j*323;rect(d,(xx,406,273,171),BG,LINE,12);text(d,(xx+136,428),f'GPU {j}',23,INK,True,anchor='mt')
            if x==55:
                rect(d,(xx+26,475,221,54),LIGHTBLUE,col,10);text(d,(xx+136,502),'Same model',23,col,True,anchor='mm');text(d,(xx+136,553),f'Batch {j+1}',22,MUTED,anchor='mm')
            else:
                rect(d,(xx+26,475,221,54),LIGHTTEAL,col,10);text(d,(xx+136,502),f'Model part {j+1}',23,col,True,anchor='mm');text(d,(xx+136,553),'Intermediate tensors',19,MUTED,anchor='mm')
        arrow(d,(x+320,492),(x+365,492),col,3)
        text(d,(x+340,630),'Synchronize gradients' if x==55 else 'Communicate between partitions',23,col,True,anchor='mm')
    save(im,'advanced/parallelism')


def vlm():
    im,d=frame('Vision-language model: two input modalities','Advanced concepts','A typical VLM maps image features into a language model alongside text tokens; exact architectures vary.')
    for y,label,body,color,tint in [(235,'Image','Pixels and visual features',BLUE,LIGHTBLUE),(471,'Text prompt','Instructions or question',TEAL,LIGHTTEAL)]:
        card(d,(55,y,300,162),label,body,color,tint);arrow(d,(355,y+81),(416,y+81))
    card(d,(416,235,320,162),'Vision encoder','Image features or visual tokens',BLUE,LIGHTBLUE)
    card(d,(416,471,320,162),'Tokenizer','Text tokens',TEAL,LIGHTTEAL)
    arrow(d,(736,316),(810,433));arrow(d,(736,552),(810,433));card(d,(810,353,330,160),'Language model','Fuses visual + text context',GOLD,LIGHTGOLD);arrow(d,(1140,433),(1180,433));card(d,(1180,353,265,160),'Output','Text or JSON',GREEN,'#E8F4E9')
    save(im,'advanced/vlm-architecture')


def fanout(name,title,category,subtitle,left,middle,right,note):
    im,d=frame(title,category,subtitle)
    card(d,(55,355,315,170),left[0],left[1],BLUE,LIGHTBLUE)
    card(d,(1110,355,335,170),right[0],right[1],TEAL,LIGHTTEAL)
    step=132 if len(middle)==3 else 100
    top=250 if len(middle)==3 else 235
    for i,(label,body) in enumerate(middle):
        y=top+i*step;h=112 if len(middle)==3 else 88;c=PALETTE[i+1]
        rect(d,(510,y,450,h),WHITE,LINE,12)
        text(d,(530,y+11),label,27,c,True)
        block(d,(530,y+47,410,h-49),body,21,MUTED)
        arrow(d,(370,440),(510,y+h/2),SLATE,3)
        arrow(d,(960,y+h/2),(1110,440),SLATE,3)
    rect(d,(55,651,1390,44),LIGHTTEAL,None,9);block(d,(75,659,1350,33),note,22,TEAL,True)
    save(im,name)


def adapter_inference():
    im,d=frame('Adapter-based inference','Inference and deployment','The adapter, base model, and tokenizer jointly define the inference contract.')
    for i,(label,body) in enumerate([('Base model','Exact compatible model and revision'),('LoRA adapter','Learned adapter weights'),('Tokenizer','Matching chat template')]):
        y=235+i*142;rect(d,(55,y,415,116),WHITE,LINE,12);text(d,(76,y+12),label,28,PALETTE[i],True);block(d,(76,y+55,365,52),body,23,MUTED)
        arrow(d,(470,y+58),(645,389),SLATE,3)
    card(d,(645,305,345,170),'Generation','Raw model completion',GOLD,LIGHTGOLD)
    arrow(d,(990,390),(1070,390));card(d,(1070,305,375,170),'Validation','Check schema and audit record',TEAL,LIGHTTEAL)
    rect(d,(55,650,1390,44),LIGHTTEAL,None,9);text(d,(750,672),'Preserve revision, adapter metadata and evaluation results; respect independent licenses.',22,TEAL,True,anchor='mm')
    save(im,'deployment/adapter-artifacts')


def main():
    banner()
    terminal('terminal/session','Navigate and inspect files','Linux essentials','Commands are typed in a shell. This example demonstrates a safe practice directory.',
             ['$ pwd','/home/username','$ mkdir -p hpc-practice','$ cd hpc-practice','$ ls -lah','total 8K'],[('pwd','Show current location.'),('mkdir / cd','Create and enter a practice directory.'),('ls -lah','List files with readable sizes.')],'Example only: your real username and working path will differ.')
    flow('terminal/paths','Read a Linux path','Linux essentials','Each slash moves to another directory. A path beginning with / is absolute.',[(' / ','Filesystem root'),('home','Home directories'),('username','Your account'),('HPC-Tutorial','Project folder'),('scripts','Python and job scripts')],'Relative paths start from the current directory; ~ expands to your home directory.')
    hpc_architecture();core_comparison();memory()
    quadrants('hpc/compute-environments','Choose a computing environment','HPC fundamentals','Match the environment to the experiment rather than assuming one platform is always best.',[('ARC cluster','Shared GPU allocations and Slurm scheduling.'),('Google Colab','Interactive notebook sessions; temporary runtime.'),('DGX Spark','Local AI workstation; ARM64 compatibility matters.'),('Local GPU','Fast experimentation; device memory limits.')],'The course offers portable commands. ARC, Spark and GPU execution must be validated on your actual system.')
    flow('hpc/arc-access','Connect to ARC and submit work','ARC access','Connection and authentication must use the university-approved workflow.',[('Workstation','Open SSH client'),('Authenticate','Approved account / access'),('Login node','Inspect code and data'),('Submit job','Request resources'),('Compute node','Run allocated workload')],'Avoid expensive computation on login nodes; inspect current RCS instructions.')
    quadrants('hpc/storage','Match storage to the lifetime of your data','ARC access','Use only authorized storage; quotas, backup policies and retention vary by institution.',[('Home','Small code and configuration files.'),('Project / work','Reusable data and durable checkpoints.'),('Job scratch','Temporary, replaceable intermediates.'),('Archive / backup','Final results and provenance.')],'Before a job ends, copy valuable artifacts to approved persistent storage.')
    flow('hpc/environment-stack','A compatible GPU software stack','Software environments','A portable Python environment still depends on the host driver and compatible binary builds.',[('GPU + driver','Hardware and NVIDIA driver'),('PyTorch','Compatible CUDA build'),('Transformers / PEFT','Model and adapters'),('TRL','SFT and GRPO trainer'),('Tutorial code','Dataset, scripts and tests')],'Check compatibility on the allocated compute node and record installed versions.')
    quadrants('hpc/environment-isolation','Keep training and serving environments separate','Software environments','Different tools can have different PyTorch and CUDA dependencies.',[('CPU data','Text readers, preprocessing, tests.'),('Training','PyTorch, Transformers, PEFT, TRL.'),('Serving','vLLM and Synthetic Data Kit.'),('Notebooks','Jupyter and optional plotting libraries.')],'Activate the correct environment before the job starts; avoid installing everything into one environment.')
    flow('hpc/slurm-lifecycle','Life of a Slurm job','Slurm scheduling','Submission requests resources. A pending job waits for an allocation, then runs on compute nodes.',[('Submit','sbatch job.sbatch'),('Pending','Wait for resources'),('Running','Read job logs'),('Finished','Check job state'),('Review','Validate exit code')],'Use squeue while active and sacct afterward; disappearance from the queue is not proof of success.')
    fanout('hpc/slurm-array','A job array maps tasks to independent chunks','Slurm scheduling','One manifest supplies task IDs; each task writes to a separate output directory.',('Manifest','Four chunk paths'),[('Task 0','chunk_00000'),('Task 1','chunk_00001'),('Task 2','chunk_00002'),('Task 3','chunk_00003')],('Export','Verify and merge results'),'Slurm may schedule independent tasks concurrently; merge only after successful completion.')
    terminal('hpc/sbatch-resources','Understand the resource request','Slurm scheduling','This single-GPU illustrative job requests one task, host memory and a maximum wall time.',
             ['#SBATCH --ntasks=1','#SBATCH --cpus-per-task=4','#SBATCH --gres=gpu:1','#SBATCH --mem=16G','#SBATCH --time=01:00:00','srun python scripts/sft_train.py ...'],[('CPU / GPU','CPU cores support the workload; GPU has separate VRAM.'),('Host memory','--mem requests RAM, not VRAM.'),('Time','The allocation stops at its wall-time limit.')],'Partition, account, memory and GPU syntax are site-specific; use a complete job template from the repository.')
    flow('training/next-token','Language models predict the next token','LLM concepts','The model estimates a distribution over possible next tokens; decoding selects from it.',[('Text','Input prompt'),('Tokenizer','Convert text to IDs'),('LLM','Calculate token logits'),('Decode','Greedy or sampling'),('Append','Repeat until stop')],'A model does not always choose the most likely token; decoding strategy affects outputs.')
    lora()
    quadrants('training/quantization','Full fine-tuning, LoRA and QLoRA','LLM concepts','Parameter efficiency and weight precision are different choices; each changes memory or training behavior.',[('Full fine-tuning','Update the base model weights.'),('LoRA','Freeze base weights; train low-rank adapters.'),('QLoRA','Store frozen base weights at low precision; train adapters.'),('This tutorial','Standard LoRA reference implementation; no 4-bit dependency.')],'Quantization reduces weight storage, not necessarily activation, optimizer or runtime overhead.')
    flow('data/qa-pipeline','Document-to-QA pipeline','Dataset construction','Start with material you have permission to process; review generated pairs against the source.',[('Extract','Text from source'),('Chunk','Bounded overlaps'),('Generate','vLLM + SDK'),('Curate','Filter and dedupe'),('Export','Reviewed JSONL')],'Keep provenance and avoid cross-split leakage from overlapping chunks.')
    chunk_overlap()
    quadrants('data/qa-review','QA quality review','Dataset construction','Synthetic output is a candidate dataset, not automatic ground truth.',[('Grounding','Answer facts are supported by the source chunk.'),('Answerability','Question is clear, specific and answerable.'),('Coverage','Review topics, near-duplicates and missing concepts.'),('Privacy and splits','Remove sensitive data and group related chunks.')],'Retain rejected examples for inspection where authorized; never silently restore rejected pairs.')
    mask()
    flow('training/sft-workflow','Single-GPU SFT workflow','Supervised fine-tuning','The tutorial transforms data into chat prompt–completion pairs and saves the trained adapter.',[('JSONL','Load and validate'),('Chat template','Prepare prompt + target'),('LoRA','Attach trainable weights'),('SFTTrainer','Optimize completion loss'),('Artifacts','Save adapter + metadata')],'Use a new output directory and evaluate on examples not used during training.')
    flow('training/arc-sft','From local code to ARC training','Single-GPU Slurm lab','The exact same trainer runs inside an allocated GPU job with a site-compatible environment.',[('Prepare','Data and requirements'),('Transfer','Approved persistent storage'),('Submit','sbatch SFT template'),('Monitor','Logs / job accounting'),('Preserve','Adapter + run metadata')],'A successful job exit is necessary, but evaluation is required to assess model quality.')
    grpo()
    quadrants('training/reward-design','Design verifiable rewards','Reinforcement learning','The tutorial checks strict JSON and ordinal distance; it does not score factual rationale quality.',[('Schema check','Exact keys, ordinal labels, nonempty rationale list.'),('Label score','Exact: 2; one level away: 1; two levels: 0.25.'),('Format bonus','0.2 for a schema-valid completion.'),('Failure case','Malformed or invalid response receives 0.')],'Maximum score = 4.2 (two exact labels + schema bonus). Scores describe the fictional task only.')
    confusion()
    fanout('evaluation/fair-comparison','Compare the same held-out records','Evaluation','Base, SFT and SFT+GRPO use the same base revision, prompt and decoding settings.',('Fixed split','Same expected IDs'),[('Base','Raw predictions'),('SFT','Raw predictions'),('SFT + GRPO','Raw predictions')],('Score each','Validity, accuracy and coverage'),'Independent evaluation of identical records; compare conditional MAE together with coverage.')
    adapter_inference()
    flow('deployment/service','From batch inference to a controlled service','Inference and deployment','This conceptual architecture extends the offline inference workflow; it is not a deployed production service.',[('Client','Authorized request'),('Gateway','Authentication + limits'),('Model worker','Local or approved model'),('Validator','Checks schema'),('Client','Result and review')],'A real service also needs monitoring, access control, data minimization, failure handling and rollback.')
    parallelism();vlm()
    flow('overview/course-roadmap','End-to-end AI training roadmap','Course overview','Work through the maintained modules in order; optional GPU steps need an approved environment.',[('Linux + HPC','Environment and Slurm'),('Data','Extract and validate'),('SFT','Train LoRA'),('GRPO','Optimize verifiable rewards'),('Evaluation','Compare and deploy')],'Start with the CPU smoke test, then verify the GPU workflow on your actual target hardware.')


if __name__ == '__main__':
    main()
