"""Rough raster of the reference slide (shapes, pictures, text) for visual inspection."""
import sys, xml.etree.ElementTree as ET
from PIL import Image, ImageDraw, ImageFont
NS = {'p':'http://schemas.openxmlformats.org/presentationml/2006/main','a':'http://schemas.openxmlformats.org/drawingml/2006/main','r':'http://schemas.openxmlformats.org/officeDocument/2006/relationships'}
E=914400.0; DPI=50
root=sys.argv[1]; out=sys.argv[2]
rels={r.get('Id'):r.get('Target') for r in ET.parse(f'{root}/ppt/slides/_rels/slide1.xml.rels').getroot()}
t=ET.parse(f'{root}/ppt/slides/slide1.xml').getroot()
W,H=int(36*DPI),int(24*DPI)
img=Image.new('RGB',(W,H),'white'); d=ImageDraw.Draw(img)
FB='/ddn/scratch/nyu/awg4562/tools/fonts/inter/Inter-Bold.ttf'; FR='/ddn/scratch/nyu/awg4562/tools/fonts/inter/Inter-Regular.ttf'
def hexc(el):
    if el is None: return None
    s=el.find('.//a:srgbClr',NS); return '#'+s.get('val') if s is not None else None
def walk(node, gx=None):
    for ch in node:
        tag=ch.tag.split('}')[1]
        if tag not in('sp','pic','grpSp','cxnSp','graphicFrame'): continue
        off=ch.find('.//a:xfrm/a:off',NS); ext=ch.find('.//a:xfrm/a:ext',NS)
        if tag=='grpSp':
            # child coords: map chOff/chExt to off/ext
            x=ch.find('p:grpSpPr/a:xfrm',NS)
            o=x.find('a:off',NS); e=x.find('a:ext',NS); co=x.find('a:chOff',NS); ce=x.find('a:chExt',NS)
            g=(int(o.get('x')),int(o.get('y')),int(e.get('cx'))/max(1,int(ce.get('cx'))),int(e.get('cy'))/max(1,int(ce.get('cy'))),int(co.get('x')),int(co.get('y')))
            walk(ch,g); continue
        if off is None: continue
        X,Y,CX,CY=int(off.get('x')),int(off.get('y')),int(ext.get('cx')),int(ext.get('cy'))
        if gx: X=gx[0]+(X-gx[4])*gx[2]; Y=gx[1]+(Y-gx[5])*gx[3]; CX*=gx[2]; CY*=gx[3]
        box=[X/E*DPI,Y/E*DPI,(X+CX)/E*DPI,(Y+CY)/E*DPI]
        spPr=ch.find('p:spPr',NS)
        if tag=='pic':
            b=ch.find('.//a:blip',NS); f=rels[b.get('{%s}embed'%NS['r'])]
            im=Image.open(f'{root}/ppt/slides/'+f).convert('RGBA').resize((max(1,int(box[2]-box[0])),max(1,int(box[3]-box[1]))))
            img.paste(im,(int(box[0]),int(box[1])),im); continue
        fill=hexc(spPr.find('a:solidFill',NS)) if spPr is not None else None
        ln=spPr.find('a:ln',NS) if spPr is not None else None
        lc=hexc(ln) if ln is not None else None
        if tag=='cxnSp':
            d.line([box[0],box[1],box[2],box[3]],fill=lc or 'black',width=3); continue
        g=spPr.find('a:prstGeom',NS) if spPr is not None else None
        r=0
        if g is not None and g.get('prst')=='roundRect':
            gd=g.find('.//a:gd',NS); v=int(gd.get('fmla').split()[1]) if gd is not None else 16667
            r=v/100000*min(box[2]-box[0],box[3]-box[1])
        if fill or lc: d.rounded_rectangle(box,radius=r,fill=fill,outline=lc,width=2 if lc else 0)
        tb=ch.find('p:txBody',NS)
        if tb is None: continue
        yy=box[1]+4
        for para in tb.findall('a:p',NS):
            xx=box[0]+6; mh=0
            algn=para.find('a:pPr',NS); algn=algn.get('algn') if algn is not None else 'l'
            runs=[]
            for rr in para.findall('.//a:r',NS):
                rp=rr.find('a:rPr',NS); sz=int(rp.get('sz','1800'))/100 if rp is not None else 18
                c=hexc(rp.find('a:solidFill',NS)) if rp is not None else None
                runs.append((rr.find('a:t',NS).text or '',sz,rp is not None and rp.get('b')=='1',c or '#000'))
            tw=sum(ImageFont.truetype(FB if b else FR,int(sz/72*DPI)).getlength(s) for s,sz,b,c in runs)
            if algn=='ctr': xx=(box[0]+box[2])/2-tw/2
            for s,sz,b,c in runs:
                fnt=ImageFont.truetype(FB if b else FR,max(4,int(sz/72*DPI)))
                d.text((xx,yy),s,font=fnt,fill=c); xx+=fnt.getlength(s); mh=max(mh,sz/72*DPI*1.2)
            yy+=mh if mh else 10
walk(t.find('.//p:spTree',NS))
img.save(out)
