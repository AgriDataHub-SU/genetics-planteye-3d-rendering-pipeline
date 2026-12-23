"""Look at a PlantEye 3D scan (.ply) in your web browser.

    python view_scan.py my_scan.ply

Writes my_scan.html and opens it. Everything runs inside that one file, so it works offline and can be shared.
Needs Python 3.9 or later and numpy.
"""
import argparse
import base64
import json
import webbrowser
from pathlib import Path

import numpy as np

SCAN = ""            # optional: put the path to a scan here instead of typing it on the command line
BRIGHTNESS = 430     # raw 16-bit reading that is drawn as full brightness; lower it if your scans look dark
SIZES = {"char": "i1", "uchar": "u1", "short": "i2", "ushort": "u2", "int": "i4", "uint": "u4", "float": "f4", "double": "f8",
         "int8": "i1", "uint8": "u1", "int16": "i2", "uint16": "u2", "int32": "i4", "uint32": "u4", "float32": "f4", "float64": "f8"}


def read_scan(path):
    """Return every point in a binary .ply scan as a numpy table, with one column per measurement."""
    columns, count, in_points, seen, order = [], 0, False, 0, None
    with open(path, "rb") as f:
        if f.readline().strip() != b"ply":
            raise ValueError(f"{path} is not a .ply file")
        while True:
            raw = f.readline()
            if not raw:
                raise ValueError(f"{path} is incomplete")
            line = raw.decode("latin1").split()
            if line[:1] == ["end_header"]:
                break
            if line[:1] == ["format"]:
                order = {"binary_little_endian": "<", "binary_big_endian": ">"}.get(line[1])
            elif line[:1] == ["element"]:
                seen += 1
                in_points = line[1] == "vertex"
                if in_points:
                    count = int(line[2])
                    if seen > 1:
                        raise ValueError(f"{path} does not list its points first, which this script needs")
            elif line[:1] == ["property"] and in_points:
                columns.append((line[2], (order or "<") + SIZES[line[1]]))
        if order is None:
            raise ValueError(f"{path} is a text .ply; save it as binary first")
        table = np.fromfile(f, np.dtype(columns), count)
    if len(table) < count:
        raise ValueError(f"{path} is incomplete")
    return table[np.isfinite(table["x"]) & np.isfinite(table["y"]) & np.isfinite(table["z"])]


def true_colour(table, brightness=BRIGHTNESS):
    """Colour of each point as measured by the scanner, 0-255."""
    if "red16" in table.dtype.names:
        c = np.stack([table[k] for k in ("red16", "green16", "blue16")], 1).astype("f4") / brightness
        return (np.clip(c, 0, 1) ** 0.55 * 255).astype("u1")
    if "red" in table.dtype.names:
        return np.stack([table[k] for k in ("red", "green", "blue")], 1).astype("u1")
    return np.full((len(table), 3), 120, "u1")


def main():
    ap = argparse.ArgumentParser(description="Look at a PlantEye 3D scan (.ply) in your web browser.")
    ap.add_argument("scan", nargs="?", default=SCAN, help="the .ply file")
    ap.add_argument("--out", type=Path, help="where to save the page (default: next to the scan)")
    ap.add_argument("--brightness", type=float, default=BRIGHTNESS, help="lower is brighter (default: %(default)s)")
    ap.add_argument("--no-open", action="store_true", help="save the page without opening it")
    args = ap.parse_args()
    if not args.scan:
        ap.error("give the path to a .ply scan")
    scan = Path(args.scan).expanduser()
    if not scan.is_file():
        ap.error(f"no such file: {scan}")

    table = read_scan(scan)
    if not len(table):
        ap.error("this scan has no points")
    xyz = np.stack([table["x"], table["y"], table["z"]], 1).astype("f8")
    low = xyz.min(0)
    step = max(float(np.ptp(xyz, 0).max()) / 65535, 1e-9)        # 0.08 mm for a 5 m bench
    pack = lambda a: base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()
    data = {"n": len(table), "low": low.tolist(), "step": step, "xyz": pack(np.round((xyz - low) / step).astype("<u2")),
            "rgb": pack(true_colour(table, args.brightness)), "values": {}, "pots": None}

    layers = {"height (mm)": xyz[:, 2]}
    layers.update({name: table[k].astype("f8") for k, name in (("ndvi", "ndvi"), ("nir", "near-infrared")) if k in table.dtype.names})
    for name, v in layers.items():
        a, b = np.nanpercentile(v, [1, 99])
        scaled = np.clip((np.nan_to_num(v, nan=a) - a) / max(b - a, 1e-9), 0, 1) * 255
        data["values"][name] = {"min": float(a), "max": float(b), "data": pack(scaled.astype("u1"))}
    if "unit_id" in table.dtype.names:
        pots, index = np.unique(table["unit_id"], return_inverse=True)
        if 1 < len(pots) <= 255:
            data["pots"] = {"names": pots.tolist(), "data": pack(index.astype("u1"))}

    out = args.out or scan.with_suffix(".html")
    title = scan.stem.replace("&", "&amp;").replace("<", "&lt;")
    out.write_text(PAGE.replace("@TITLE@", title).replace("@DATA@", json.dumps(data)), encoding="utf-8")
    print(f"{len(table):,} points saved to {out}")
    if not args.no_open:
        webbrowser.open(out.resolve().as_uri())
        print("If it does not open by itself, open that file in your browser.")


PAGE = r"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>@TITLE@</title>
<style>html,body{margin:0;height:100%;overflow:hidden;font:16px system-ui,sans-serif;color:#1c1c1c;background:#f6f7f8}
canvas{position:fixed;inset:0;width:100%;height:100%;cursor:grab;touch-action:none}canvas.measuring{cursor:crosshair}
#bar{position:fixed;left:16px;top:16px;display:flex;flex-direction:column;gap:12px;width:220px;padding:16px;background:#fff;border-radius:8px;box-shadow:0 1px 6px #0003}
#bar label{display:flex;flex-direction:column;gap:4px}#bar select,#bar button{font:inherit;padding:6px 8px;border:1px solid #9aa5ad;border-radius:5px;background:#fff;color:inherit}
#bar button[aria-pressed=true]{background:#24488c;color:#fff}#ramp{height:12px;border-radius:3px;background:linear-gradient(90deg,#440154,#3b528b,#21918c,#5ec962,#fde725)}#ends{display:flex;justify-content:space-between}
[hidden]{display:none!important}#name{font-weight:600;overflow-wrap:anywhere}</style>
<canvas id="c"></canvas><div id="bar"><div id="name">@TITLE@</div>
<label>colour by<select id="by"></select></label><div id="key" hidden><div id="ramp"></div><div id="ends"><span id="a"></span><span id="b"></span></div></div>
<label id="potbox">pot<select id="pot"></select></label><label>point size<input id="size" type="range" min="1" max="8" step=".5" value="2"></label>
<button id="side">side view</button><button id="top">top view</button><button id="measure" aria-pressed="false">measure</button><div id="result" role="status" hidden></div>
<button id="save">save picture</button><div>drag to turn, right-drag to move, scroll to zoom</div></div>
<script>
const D=@DATA@,$=i=>document.getElementById(i),bytes=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0));
const cv=$('c'),gl=cv.getContext('webgl',{antialias:true,preserveDrawingBuffer:true});
if(!gl)document.body.textContent='This browser cannot show 3D (WebGL is switched off).';
const X=new Uint16Array(bytes(D.xyz).buffer),RGB=bytes(D.rgb),pot=D.pots?bytes(D.pots.data):new Uint8Array(D.n),vals={};
for(const k in D.values)vals[k]=bytes(D.values[k].data);
// the bench runs left to right (scanner y), the viewer looks along scanner x, and z is up
const vs=`attribute vec3 p;attribute vec3 c;attribute float o;uniform mat4 m;uniform float s,only,st;varying vec3 k;void main(){k=c;
gl_Position=m*vec4(p.y*st,p.z*st,p.x*st,1.);gl_PointSize=s;if(only>=0.&&abs(o-only)>.5)gl_Position=vec4(2.,2.,2.,1.);}`,
fs='precision mediump float;varying vec3 k;void main(){gl_FragColor=vec4(k,1.);}',P=gl.createProgram();
for(const[t,s]of[[gl.VERTEX_SHADER,vs],[gl.FRAGMENT_SHADER,fs]]){const h=gl.createShader(t);gl.shaderSource(h,s);gl.compileShader(h);gl.attachShader(P,h);}
gl.linkProgram(P);gl.useProgram(P);
const U=n=>gl.getUniformLocation(P,n),buf=(name,data,n,type,norm)=>{const b=gl.createBuffer(),l=gl.getAttribLocation(P,name);gl.bindBuffer(gl.ARRAY_BUFFER,b);
gl.bufferData(gl.ARRAY_BUFFER,data,gl.STATIC_DRAW);gl.enableVertexAttribArray(l);gl.vertexAttribPointer(l,n,type,norm,0,0);return b;};
buf('p',X,3,gl.UNSIGNED_SHORT,false);const cb=buf('c',RGB,3,gl.UNSIGNED_BYTE,true);buf('o',pot,1,gl.UNSIGNED_BYTE,false);gl.enable(gl.DEPTH_TEST);
const LEFT=268,wide=()=>Math.max(innerWidth-LEFT,50);   // the view sits to the right of the panel
let az=0,el=.35,dist=1,at=[0,0,0],M,only=-1,measuring=false,marks=[];
const stops=[[68,1,84],[59,82,139],[33,145,140],[94,201,98],[253,231,37]],ramp=v=>{const t=v/255*4,i=Math.min(3,t|0),f=t-i;return stops[i].map((a,j)=>a+(stops[i+1][j]-a)*f);};
function paint(){const by=$('by').value;let c=RGB;$('key').hidden=!vals[by];
 if(by==='pot'){c=new Uint8Array(D.n*3);const h=[[36,72,140],[226,73,143],[43,127,158],[232,150,60],[110,160,70],[130,90,170],[60,60,60],[200,60,60]];for(let i=0;i<D.n;i++)c.set(h[pot[i]%8],3*i);}
 else if(vals[by]){const l=Array.from({length:256},(_,i)=>ramp(i)),v=vals[by],r=D.values[by];c=new Uint8Array(D.n*3);for(let i=0;i<D.n;i++)c.set(l[v[i]],3*i);
  const f=x=>Math.abs(x)<10?x.toFixed(2):x.toFixed(0);$('a').textContent=f(r.min);$('b').textContent=f(r.max);}
 gl.bindBuffer(gl.ARRAY_BUFFER,cb);gl.bufferData(gl.ARRAY_BUFFER,c,gl.STATIC_DRAW);draw();}
function frame(){let lo=[1e9,1e9,1e9],hi=[-1e9,-1e9,-1e9];for(let i=0;i<D.n;i++)if(only<0||pot[i]===only)for(let j=0;j<3;j++){const v=X[3*i+[1,2,0][j]]*D.step;if(v<lo[j])lo[j]=v;if(v>hi[j])hi[j]=v;}
 at=lo.map((a,j)=>(a+hi[j])/2);const w=hi[0]-lo[0],h=Math.hypot(hi[1]-lo[1],hi[2]-lo[2]),r=wide()/innerHeight;dist=Math.max(h,w/r,10)*1.08/.83+(hi[2]-lo[2])/2;draw();}
function matrix(){const r=wide()/innerHeight,f=1/Math.tan(.39),n=dist/50,F=dist*20+1e4,ca=Math.cos(az),sa=Math.sin(az),ce=Math.cos(el),se=Math.sin(el);
 const R=[ca,0,-sa],Up=[-sa*se,ce,-ca*se],B=[sa*ce,se,ca*ce],e=at.map((a,j)=>a+B[j]*dist),dot=(a,b)=>a[0]*b[0]+a[1]*b[1]+a[2]*b[2],q=(F+n)/(n-F),t=2*F*n/(n-F);
 const V=[R,Up,B].map(a=>[...a,-dot(a,e)]),m=[];for(let j=0;j<4;j++)m.push(V[0][j]*f/r,V[1][j]*f,V[2][j]*q+(j==3?t:0),-V[2][j]);M=m;return{R,Up};}
let wait=0;function draw(){if(!wait)wait=requestAnimationFrame(()=>{wait=0;const d=devicePixelRatio||1,w=innerWidth*d|0,h=innerHeight*d|0;if(cv.width!==w||cv.height!==h){cv.width=w;cv.height=h;}
 matrix();gl.viewport(LEFT*d,0,wide()*d,h);gl.clearColor(.965,.969,.973,1);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);gl.uniformMatrix4fv(U('m'),false,M);gl.uniform1f(U('s'),$('size').value*d);
 gl.uniform1f(U('only'),only);gl.uniform1f(U('st'),D.step);gl.drawArrays(gl.POINTS,0,D.n);});}
function pick(px,py){matrix();const s=D.step,w=wide()/2,h=innerHeight/2;let best=-1,bd=1e9;for(let i=0;i<D.n;i++){if(only>=0&&pot[i]!==only)continue;const a=X[3*i+1]*s,b=X[3*i+2]*s,c=X[3*i]*s,
 W=M[3]*a+M[7]*b+M[11]*c+M[15];if(W<=0)continue;const x=(M[0]*a+M[4]*b+M[8]*c+M[12])/W*w+w+LEFT-px,y=h-(M[1]*a+M[5]*b+M[9]*c+M[13])/W*h-py;if(x*x+y*y<25&&W<bd){bd=W;best=i;}}return best;}
let down=null;cv.oncontextmenu=e=>e.preventDefault();cv.onpointerdown=e=>{down={x:e.clientX,y:e.clientY,far:0,move:e.button===2||e.shiftKey};cv.setPointerCapture(e.pointerId);};
cv.onpointermove=e=>{if(!down)return;const x=e.clientX-down.x,y=e.clientY-down.y;down.x=e.clientX;down.y=e.clientY;down.far+=Math.abs(x)+Math.abs(y);
 if(down.move){const{R,Up}=matrix(),k=2*Math.tan(.39)*dist/innerHeight;at=at.map((a,j)=>a-R[j]*x*k+Up[j]*y*k);}else{az-=x*.006;el=Math.max(-1.57,Math.min(1.57,el+y*.006));}draw();};
cv.onpointerup=e=>{const d=down;down=null;if(!measuring||!d||d.far>5)return;const i=pick(e.clientX,e.clientY);if(i<0){$('result').textContent='no point there, try again';return;}
 if(marks.length===2)marks=[];marks.push(i);if(marks.length===1)$('result').textContent='now click a second point';
 else{const[a,b]=marks,v=[0,1,2].map(j=>(X[3*a+j]-X[3*b+j])*D.step);$('result').textContent=`${Math.hypot(...v).toFixed(0)} mm apart, ${Math.abs(v[2]).toFixed(0)} mm in height`;}};
cv.onwheel=e=>{e.preventDefault();dist=Math.max(20,dist*Math.exp(e.deltaY*.001));draw();};onresize=draw;
for(const n of['true colour',...Object.keys(vals),...(D.pots?['pot']:[])])$('by').add(new Option(n,n));
if(D.pots){$('pot').add(new Option('all','-1'));D.pots.names.forEach((n,i)=>$('pot').add(new Option(n,i)));}else $('potbox').hidden=true;
$('by').onchange=paint;$('pot').onchange=()=>{only=+$('pot').value;frame();};$('size').oninput=draw;$('side').onclick=()=>{az=0;el=.35;frame();};$('top').onclick=()=>{az=0;el=1.57;frame();};
$('measure').onclick=()=>{measuring=!measuring;marks=[];$('measure').setAttribute('aria-pressed',measuring);cv.classList.toggle('measuring',measuring);$('result').hidden=!measuring;$('result').textContent='click a point on the plant';};
$('save').onclick=()=>{const x=Math.round(LEFT*(devicePixelRatio||1)),t=document.createElement('canvas'),a=document.createElement('a');t.width=cv.width-x;t.height=cv.height;
 t.getContext('2d').drawImage(cv,-x,0);a.download=document.title+'.png';a.href=t.toDataURL('image/png');a.click();};
frame();
</script></html>"""

if __name__ == "__main__":
    main()
