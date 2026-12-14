"""Dump layout/style info from an unzipped pptx slide (reference analysis only)."""
import sys, re
import xml.etree.ElementTree as ET
NS = {'p':'http://schemas.openxmlformats.org/presentationml/2006/main',
      'a':'http://schemas.openxmlformats.org/drawingml/2006/main',
      'r':'http://schemas.openxmlformats.org/officeDocument/2006/relationships'}
E = 914400.0
root = sys.argv[1]
rels = ET.parse(f'{root}/ppt/slides/_rels/slide1.xml.rels').getroot()
rmap = {r.get('Id'): r.get('Target') for r in rels}
t = ET.parse(f'{root}/ppt/slides/slide1.xml').getroot()
def col(el):
    if el is None: return None
    s = el.find('.//a:srgbClr', NS)
    if s is not None:
        a = s.find('a:alpha', NS)
        return '#'+s.get('val') + (f"@{int(a.get('val'))/1000:.0f}%" if a is not None else '')
    s = el.find('.//a:schemeClr', NS)
    if s is not None: return 'scheme:'+s.get('val')
    if el.find('a:noFill', NS) is not None: return 'none'
    return None
def walk(node, depth=0):
    for ch in node:
        tag = ch.tag.split('}')[1]
        if tag not in ('sp','pic','grpSp','graphicFrame','cxnSp'): continue
        nv = ch.find('.//p:cNvPr', NS)
        name = nv.get('name') if nv is not None else ''
        off = ch.find('.//a:xfrm/a:off', NS); ext = ch.find('.//a:xfrm/a:ext', NS)
        pos = ''
        if off is not None:
            pos = f"x={int(off.get('x'))/E:6.2f} y={int(off.get('y'))/E:6.2f} w={int(ext.get('cx'))/E:6.2f} h={int(ext.get('cy'))/E:6.2f}"
        spPr = ch.find('p:spPr', NS)
        geom = ''; fill=''; ln=''
        if spPr is not None:
            g = spPr.find('a:prstGeom', NS)
            if g is not None:
                geom = g.get('prst')
                gd = g.find('.//a:gd', NS)
                if gd is not None: geom += f"({gd.get('fmla')})"
            for fk in ('a:solidFill','a:gradFill','a:noFill'):
                f = spPr.find(fk, NS)
                if f is not None:
                    fill = fk[2:]+':'+(col(f) or '') if fk!='a:gradFill' else 'grad:'+','.join(c for c in [col(gs) for gs in f.findall('.//a:gs',NS)] if c)
                    break
            l = spPr.find('a:ln', NS)
            if l is not None:
                ln = f"ln w={int(l.get('w','0'))/12700:.1f}pt {col(l)}"
        extra=''
        if tag=='pic':
            b = ch.find('.//a:blip', NS)
            extra = 'img='+rmap.get(b.get('{%s}embed'%NS['r']),'?') if b is not None else ''
        print('  '*depth + f"[{tag}] {name!r} {pos} {geom} {fill} {ln} {extra}")
        tb = ch.find('p:txBody', NS)
        if tb is not None:
            bp = tb.find('a:bodyPr', NS)
            for para in tb.findall('a:p', NS):
                txt=''; styles=set()
                algn = para.find('a:pPr', NS); algn = algn.get('algn') if algn is not None else None
                bu = para.find('a:pPr/a:buChar', NS)
                for r in para.findall('.//a:r', NS):
                    rp = r.find('a:rPr', NS); tx = r.find('a:t', NS).text or ''
                    txt += tx
                    if rp is not None:
                        lat = rp.find('a:latin', NS)
                        styles.add((rp.get('sz'), rp.get('b'), rp.get('i'), lat.get('typeface') if lat is not None else None, col(rp.find('a:solidFill',NS))))
                if txt.strip():
                    print('  '*depth + f"    > {txt[:110]!r} algn={algn} bu={'Y' if bu is not None else ''} {sorted(styles, key=str)}")
        if tag=='grpSp': walk(ch, depth+1)
        if tag=='graphicFrame':
            for tr in ch.findall('.//a:tr', NS):
                cells=[]
                for tc in tr.findall('a:tc', NS):
                    cells.append(''.join(x.text or '' for x in tc.findall('.//a:t',NS)))
                rp = tr.find('.//a:rPr', NS)
                print('  '*depth+'    | '+' | '.join(cells)+f"   sz={rp.get('sz') if rp is not None else None}")
walk(t.find('.//p:spTree', NS))
bg = t.find('.//p:bg', NS)
print('bg', col(bg) if bg is not None else None)
