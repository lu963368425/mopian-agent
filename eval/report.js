"use strict";
const $ = id => document.getElementById(id);
const D = JSON.parse($("data").textContent);
$("data").remove();
const [A,B]=D.overview, [ma,mb]=D.manifests.map(m=>m.stamp);
const labels={identified:"品类识别",subject:"主体 P@5",design:"设计 P@5",consistency:"商品一致性",aesthetic:"商业审美",render:"生成均时",elapsed:"全流程均时",api_cny:"API 总费用"};
const views=["场景海报","白底主图","卖点展示","细节特写"];
const keys=Object.keys(D.paired);
const esc=s=>String(s).replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;").replaceAll('"',"&quot;");
function fmt(k,v,diff=false){
  if(v==null)return "—";
  const pct=["identified","subject","design","pct"].includes(k), sec=["render","elapsed"].includes(k);
  const n=pct? v*100:v;
  const str=n.toFixed(pct?1:diff&&["aesthetic","consistency"].includes(k)?4:k==="consistency"?3:k==="api_cny"&&Math.abs(n)>0?5:2);
  return (diff&&Number(str)>0?"+":"")+(k==="api_cny"?"¥":"")+str+(pct?(diff?" pp":"%"):sec?" s":"");
}
const factor=k=>["render","elapsed","api_cny"].includes(k)?-1:1;
function delta(k,v){
  const dir=v*factor(k);
  return '<span class="'+(Math.abs(dir)<1e-9?"neutral":dir>0?"pos":"neg")+'">'+fmt(k,v,true)+'</span>';
}
const isP20=D.profiles[0]==="p19/hybrid" && /^p20[\w-]*\/hybrid$/.test(D.profiles[1]);
const profiles=D.stage21?["第二十阶段","第二十一阶段"]:isP20?["第十九阶段","第二十阶段"]:D.profiles.map(x=>x.endsWith("/hybrid")?"混合检索":"基础视觉");
if(isP20){
  $("method-pair").textContent="两版均使用混合检索。第二十阶段加入局部结构语义、轮廓和包装文字证据，并引入同商品主图辅助设计图排序。基于同批错例调整过规则，结果只能反映本批回归。区间以商品为单位做 2,000 次配对重采样，不代表新商品表现。";
  document.querySelector("h1").textContent="细粒度检索与成图质量回归";
}
$("context").textContent=A.n+" 款商品 · "+Object.keys(D.categories).length+" 个品类 · 完成 "+A.success+" / "+B.success+" 套（A / B） · 共 "+((A.success+B.success)*4)+" 张成图";
$("legend").innerHTML=profiles.map((name,i)=>'<span><i class="dot '+(i?'b':'')+'"></i>'+("AB"[i])+"  "+name+" · "+esc(D.profiles[i])+'</span>').join("");
$("gate").textContent=D.reasons.length?"待复核 · "+D.reasons.join("，"):"✓ 通过预设回归检查";
$("gate").className=D.reasons.length?"neg":"pos";
$("kpis").innerHTML=["identified","subject","design","consistency","aesthetic","render"].map(k=>{
  let diff=D.paired[k]?.delta;
  if(k==="identified")diff=B[k]-A[k];
  return '<div class="kpi"><span class="minor">B '+labels[k]+'</span><strong>'+fmt(k,B[k])+'</strong><span class="minor">A '+fmt(k,A[k])+'</span><b>'+delta(k,diff)+'</b></div>';
}).join("");
function tr(cells){return "<tr>"+cells.map(v=>"<td>"+v+"</td>").join("")+"</tr>"}
$("metrics").innerHTML=keys.map(k=>{
  const v=D.paired[k], up=factor(k)>0?v.up:v.down;
  return tr([labels[k],fmt(k,A[k]),fmt(k,B[k]),delta(k,v.delta),v.ci95?v.ci95.map(n=>fmt(k,n,true)).join(" 至 "):"—",
    [up,v.n-v.up-v.down,v.down+v.up-up].join(" / "),v.n]);
}).join("");
function flagName(value){
  const [k,code]=value.split(".");
  const prefix={scene:"海报",white:"白底",feature:"卖点",detail:"细节",set:"套图"}[k]||k;
  return prefix+" · "+({border:"边缘不纯白",small:"主体偏小",cropped:"可能裁切",off_center:"偏离中心",repeated:"画面相似",flat:"画面单一",size:"尺寸异常",identity:"主体来源",contrast:"文字对比",sparse:"主体留白",claim:"文案依据"}[code]||code);
}
const extra=[
 ["执行成功",r=>r.success+" / "+r.n],["识别品类与目录完全相符",r=>fmt("pct",r.identified)],
 ["主体 Top 1",r=>fmt("pct",r.subject_p1)],["设计 Top 1",r=>fmt("pct",r.design_p1)],
 ["主体返回率",r=>fmt("pct",r.subject_coverage)],["设计返回率",r=>fmt("pct",r.design_coverage)],
 ["生成 P50 / P95",r=>fmt("render",r.render_p50)+" / "+fmt("render",r.render_p95)],
 ["全流程 P50 / P95",r=>fmt("render",r.elapsed_p50)+" / "+fmt("render",r.elapsed_p95)],
 ["模型请求 / 已确认 Token",r=>r.requests+" / "+r.tokens],["API 总费用",r=>fmt("api_cny",r.api_cny)],
 ["费用未知的样本",r=>r.unknown_cost],
 ...["scene","white","feature","detail"].map((k,i)=>[views[i]+" · 一致性 / 审美",r=>fmt("consistency",r.views[k].consistency)+" / "+fmt("aesthetic",r.views[k].aesthetic)])
];
$("extra").innerHTML=extra.map(([name,f])=>tr([name,f(A),f(B)])).join("");
function el(type,text,cls){
  const n=document.createElement(type);if(text!=null)n.textContent=text;if(cls)n.className=cls;return n;
}
function button(text,action){
  const n=el("button",text);n.type="button";n.onclick=action;return n;
}
function selected(b,test){b.setAttribute("aria-pressed",String(test))}
const categories=Object.keys(D.categories);
const worse=D.pairs.filter(p=>p.sides[0].subject>p.sides[1].subject||p.sides[0].design>p.sides[1].design);
const emptyCount=D.pairs.filter(p=>!p.sides[1].subject_hits.length&&!p.sides[1].design_hits.length).length;
$("exceptions").textContent=worse.length+" 款至少一个库的同类命中率下降，候选组有 "+emptyCount+" 款双库均未返回参考图。";
$("inspect").disabled=!worse.length;
$("inspect").onclick=()=>{$("category").value="";$("focus").value="worse";mode="subject";filter();$("samples").scrollIntoView()};
for(const k of [...keys,"identified"])$("measure").add(new Option(labels[k],k));
$("category").add(new Option("全部品类",""));
for(const c of categories)$("category").add(new Option(c,c));
function bars(){
  const k=$("measure").value;
  const bound=k==="aesthetic"?5:factor(k)>0?1:Math.max(1,...Object.values(D.categories).flat().map(x=>Math.ceil(x[k]||0)));
  $("scale").textContent="范围 0 – "+fmt(k,bound)+" · pp 为百分点";
  $("groups").replaceChildren();
  for(const [c,[left,right]] of Object.entries(D.categories).sort((a,b)=>factor(k)*(a[1][1][k]-b[1][1][k]))){
    const b=button("",()=>{$("category").value=c;$("focus").value="all";filter();$("samples").scrollIntoView();});
    b.className="metric";
    const track=el("span",null,"track");
    for(const item of [left,right]){
      const rail=el("span",null,"rail"), mark=el("i");
      mark.style.width=Math.max(0,Math.min(100,(item[k]||0)/bound*100))+"%";
      rail.append(mark);track.append(rail);
    }
    const change=left[k]==null||right[k]==null?null:right[k]-left[k];
    const diff=el("span",null,"delta");diff.innerHTML=delta(k,change);
    const val=el("span",null,"v");val.append(el("span",fmt(k,left[k]),"minor")," → ",fmt(k,right[k]));
    const label=el("span",c+" ");label.append(el("small",left.n));
    b.append(label,track,val,diff);
    $("groups").append(b);
  }
}
$("measure").onchange=bars;bars();
let current=0,visible=[],mode="shots";
const modes={shots:"套图",subject:"主体 Top 5",design:"设计 Top 5"};
for(const [k,name] of Object.entries(modes)){
  const b=button(name,()=>{mode=k;draw()});b.dataset.mode=k;$("mode").append(b);
}
function image(id,label,caption,cls){
  const fig=el("figure"),pic=el("img");
  pic.src=D.images[id];pic.alt=label;
  const b=button("",()=>{$("caption").textContent=label;$("large").src=pic.src;$("zoom").showModal();});
  b.append(pic);b.setAttribute("aria-label","放大 "+label);
  fig.append(b,el("figcaption",caption,cls));return fig;
}
$("close").onclick=()=>$("zoom").close();
function choose(i){current=i;draw()}
function draw(){
  const pair=visible[current], box=$("compare");
  for(const b of $("mode").children)selected(b,b.dataset.mode===mode);
  $("prev").disabled=current===0;$("next").disabled=current+1>=visible.length;
  $("pick").selectedIndex=pair?current:-1;
  $("counter").textContent=(pair?current+1:0)+" / "+visible.length;
  for(const b of $("rows").children)selected(b,b.textContent===pair?.id);
  box.replaceChildren();
  if(!pair){box.append(el("p","没有符合条件的商品。"));return}
  const query=el("div",null,"query"),meta=el("div",null,"meta");
  const platform={jd:"京东",brand:"品牌站",amazon:"Amazon",pdd:"拼多多",taobao:"淘宝"}[pair.channel]||pair.channel;
  meta.append(el("h3",pair.category),el("p",pair.id+" · "+platform));
  for(const k of ["subject","design","consistency","aesthetic","render"]){
    const [a,b]=pair.sides.map(s=>s[k]);
    meta.append(el("p",labels[k]),el("b",fmt(k,a)+" → "+fmt(k,b)));
  }
  query.append(image(pair.image,pair.id+" 原图","输入底图"),meta);box.append(query);
  pair.sides.forEach((s,i)=>{
    const col=el("div"), title=el("div",null,"case-label");
    title.append(el("span","AB"[i],"letter "+(i?"b":"")),el("h3",profiles[i]),el("span","识别为 "+s.identified,"minor"));
    col.append(title);
    if(s.error)col.append(el("p",s.error,"neg"));
    const g=el("div",null,"gallery"+(mode==="shots"?"":" hits"));
    if(mode==="shots"){
      s.shots.forEach((shot,j)=>{
        const label=views[j]+" · "+fmt("consistency",shot.cos)+(shot.ad!=null?" / "+fmt("aesthetic",shot.ad):"");
        g.append(image(shot.image,pair.id+" · "+"AB"[i]+" · "+label,label));
      });
      col.append(g,el("p","图下为一致性 / 审美。白底图仅评一致性。","meta"));
    }else{
      const hits=s[mode+"_hits"];
      for(let j=0;j<5;j++){
        const hit=hits[j];
        if(!hit){g.append(el("div","未返回","empty"));continue}
        const ok=hit.label===pair.category, label=(hit.added?"新增 · ":"")+(j+1)+" · "+hit.label+" "+hit.score.toFixed(3);
        g.append(image(hit.image,pair.id+" · "+"AB"[i]+" · "+label,label+(ok?" ✓":" ×"),ok?"pos":"neg"));
      }
      col.append(g);
    }
    if(s.pixels && mode==="shots"){
      const m=s.pixels;
      col.append(el("p","主体长边 "+fmt("pct",m.white_extent)+" · 中心偏移 "+fmt("pct",m.center_offset)+" · 最小差异 "+fmt("pct",m.minimum_difference),"meta"));
      col.append(el("p","构图相关 "+m.layout_similarity.toFixed(2)+" · 放大估计 ≥ "+m.enlargement.toFixed(2)+" 倍","meta"));
      if(m.flags.length)col.append(el("p",m.flags.map(flagName).join(" / "),"neg"));
    }
    if(i===1 && pair.audit && mode==="shots"){
      const audit=pair.audit,k=audit.target;
      col.append(el("p",audit.summary,audit.status==="replaced"?"pos":"meta"));
      if(k){
        col.append(el("p",audit.reason+" · "+audit.original+" → "+audit.alternative,"meta"));
        if(audit.trial[k]){
          const before=audit.before[k],after=audit.trial[k];
          const shift=field=>[before,after].map(x=>x[field].toFixed(3)).join(" → ");
          col.append(el("p","新版内试排前后 · 一致性 "+shift("identity")+" · 审美 "+shift("appeal")+" · 角色匹配差值 "+shift("relevance")+" · 最高构图相关 "+shift("repetition"),"meta"));
        }
      }
    }
    if(s.warnings.length)col.append(el("p","工具提醒 · "+s.warnings.join(" / "),"meta"));
    box.append(col);
  });
}
function filter(){
  const category=$("category").value,f=$("focus").value;
  visible=D.pairs.filter(p=>{
    if(category&&category!==p.category)return false;
    const [a,b]=p.sides;
    if(f==="added")return b.design_hits.some(h=>h.added);
    if(["retained","replaced","passed"].includes(f))return p.audit?.status===f;
    if(f==="cross")return b.design_hits.some(h=>h.label!==p.category);
    if(f==="similar")return b.pixels?.layout_similarity>=D.diagnostics.similar;
    if(f==="large")return b.pixels?.enlargement>=D.diagnostics.large;
    if(f==="flags")return !!b.pixels?.flags.length;
    if(f==="unknown")return b.identified!==p.category;
    if(f==="miss")return b.subject<1||b.design<1;
    if(f==="failed")return a.error||b.error;
    if(f==="worse")return a.subject>b.subject||a.design>b.design;
    return f==="all"||(a[f]!=null&&b[f]!=null&&a[f]>b[f]);
  });
  $("pick").replaceChildren();$("rows").replaceChildren();
  visible.forEach((p,i)=>{$("pick").add(new Option(p.id+" · "+p.category,String(i)));$("rows").append(button(p.id,()=>choose(i)))});
  choose(0);
}
$("category").onchange=filter;$("focus").onchange=filter;$("pick").onchange=e=>choose(Number(e.target.value));
$("prev").onclick=()=>choose(current-1);$("next").onclick=()=>choose(current+1);filter();
const g=D.policy;
$("method").textContent="A / B 使用 "+ma.workers+" / "+mb.workers+" 个进程。生成时间取制图工具的实际耗时，全流程从读取底图到交付，不含预加载和独立打分。费用来自 Harness 模型调用记录，未定价留空。本次为本地合成，未计电力、设备等本机成本。";
$("criteria").textContent="正式检查要求 "+g.count+" 款、候选完成率 "+fmt("pct",g.min_success)+"，无外部请求。主体及设计 P@5 降幅分别不超过 "+fmt("pct",g.max_drop.subject,true).replace("+","")+" 和 "+fmt("pct",g.max_drop.design,true).replace("+","")+"，一致性、审美降幅不超过 "+g.max_drop.consistency+"、"+g.max_drop.aesthetic+"。生成 P95 不超过基线的 "+g.max_render_p95_ratio+" 倍。";
D.manifests.forEach(({stamp,started},i)=>{
 const part=el("div",null,"meta");
 part.append(el("h3","AB"[i]+" · "+D.profiles[i]),el("p",started+" · "+stamp.host.join(" / ")));
 for(const [label,value] of Object.entries({Git:stamp.git+(stamp.dirty?" (dirty)":""),代码:stamp.code,样本:stamp.suite,图库:stamp.gallery["visual-library.sqlite3"],模型:stamp.models,适配器:stamp.adapter,封存记录:D.evidence_sha256[i]})){
   const p=el("p",label+" ");p.append(el("code",value));part.append(p);
 }
 $("versions").append(part);
});
$("pixel-stats").innerHTML=D.pixels.map((p,i)=>tr([
  "AB"[i]+" · "+profiles[i], ...["white_extent","white_occupancy","border_clean","center_offset","minimum_difference"].map(k=>fmt("pct",p[k])),
  p.flagged+" / "+p.n
])).join("");
for (const [id,key,field] of [["similar","layout_count","构图相近"],["large","enlarged_count","底图大幅放大"]]){
  const [a,b]=D.pixels.map(x=>x[key]);
  $(id).textContent=field+"　"+a+" → "+b+" 套";
  $(id).disabled=!b;
  $(id).onclick=()=>{$("category").value="";$("focus").value=id;mode="shots";filter();$("samples").scrollIntoView()};
}
$("flagged").disabled=!D.pixels[1].flagged;
$("flagged").onclick=()=>{$("category").value="";$("focus").value="flags";mode="shots";filter();$("samples").scrollIntoView()};
function displayLive(l){
  $("live").hidden=false;$("live-link").hidden=false;
  const box=$("live-content"),p=D.pairs[l.index],base=p.sides[1],counts=l.counts;
  const info=el("div",null,"meta"),intro=el("div",null,"live-brief");
  intro.append(image(p.image,p.id+" 输入底图","冻结底图"));
  if(l.pictures["plate.png"]!=null)intro.append(image(l.pictures["plate.png"],"GLM-Image 返回的空景","模型原始空景"));
  const cost=l.cost==null?"未知":"¥"+Number(l.cost).toFixed(6);
  info.append(el("h3","DeepSeek Flash × "+counts.chat+"　/　视觉 Flash × "+counts.reference+"　/　GLM-Image × "+counts.image),
    el("p","确认 "+l.audit.confirmed_tokens.toLocaleString()+" Token · 项目估价 "+cost+" · 仅查冻结双库，不计入 100 款离线回归。"),
    el("p",l.ok?"识别为 "+l.identified+" · "+l.background+" · "+(l.review==="passed"?"一致性质检通过":"质检 "+(l.review||"未完成")):"校准未交付 · "+l.error));
  intro.append(info);box.append(intro);
  $("show-speaker").onclick=()=>{$("category").value="";$("focus").value="all";mode="design";filter();choose(l.index);$("samples").scrollIntoView()};
  if(!l.ok)return;
  const panels=el("div",null,"live-rail"),switches=el("div",null,"buttons");
  const versions=["A 旧版本地","B 新版本地","真实模型"];
  function switchSet(version){
    [...switches.children].forEach((btn,j)=>selected(btn,j===version));
    panels.replaceChildren();
    ["scene","white","feature","detail"].forEach((k,i)=>{
      const remote=version===2;
      const shot=remote?l.shots[k]:p.sides[version].shots[i];
      if(!shot)return;
      const cap=views[i]+" · "+fmt("consistency",remote?shot.cosine:shot.cos)+(shot.ad!=null?" / "+fmt("aesthetic",shot.ad):"");
      panels.append(image(remote?l.pictures[k+".jpg"]:shot.image,p.id+" · "+versions[version]+" · "+cap,cap));
    });
    if(!panels.children.length)panels.append(el("p","此组未交付成图。"));
  }
  versions.forEach((name,v)=>switches.append(button(name,()=>switchSet(v))));
  switchSet(2);box.append(switches,panels);
  const grid=el("div",null,"scroll");
  grid.innerHTML="<table><thead><tr><th>同一款音箱</th><th>主体 P@5</th><th>设计 P@5</th><th>一致性</th><th>商业审美</th><th>生成</th><th>全流程</th></tr></thead><tbody>"+
    [p.sides[0],base,l.scores].map((r,i)=>tr([versions[i],...["subject","design","consistency","aesthetic","render","elapsed"].map(k=>fmt(k,r[k]))])).join("")+"</tbody></table>";
  box.append(grid);
  const issues=[...l.commercial.flags,...l.commercial.layout_flags];
  box.append(el("p",(issues.length?"需复核 "+issues.map(flagName).join(" / "):"像素与版面检查未发现异常")+"。分图下方为一致性 / 审美。单次运行仅供校准，计价按本地配置估算。","meta"));
  const subjectNote=l.matching_hits?"两库前五名与本地候选顺序相同":"与最终本地版共有 "+l.shared_hits.subject+"/5 张主体图、"+l.shared_hits.design+"/5 张设计图";
  box.append(el("p","校准版本 "+(l.git||"未登记").slice(0,7)+" · "+subjectNote+"。卖点与细节构图相关 "+l.diagnostic.layout_similarity.toFixed(2)+" · 估计主体放大至少 "+l.diagnostic.enlargement.toFixed(2)+" 倍。","meta"));
  if(l.notes)box.append(el("p","人工复核 · "+l.notes,"meta"));
  const refs=el("details");
  refs.append(el("summary","查看真实测试时的检索候选"));
  for(const k of ["subject","design"]){
    const rail=el("div",null,"live-rail");
    const label=k==="subject"?"主体":"设计";
    refs.append(el("p",label+"库 · 召回候选，非全部送入模型","meta"));
    l.candidates[k].forEach((hit,j)=>rail.append(image(hit.image,label+" "+(j+1), (j+1)+" · "+hit.category)));
    refs.append(rail);
  }
  box.append(refs);
  const more=el("details"),calls=el("div",null,"scroll");
  more.append(el("summary","查看模型调用明细"));
  calls.innerHTML="<table><thead><tr><th>操作</th><th>耗时</th><th>Token</th><th>API 估价</th><th>状态</th></tr></thead><tbody>"+
    l.audit.calls.map(c=>tr([esc(({reference:"参考图分析",chat:"创作决策",image:"背景生成",screen:"空景复核",review:"成品质检"})[c.operation]||c.operation),fmt("render",c.elapsed_ms/1000),c.total_tokens??"—",c.cost_cny==null?"未知":"¥"+Number(c.cost_cny).toFixed(6),c.error?esc(c.error):"成功"])).join("")+"</tbody></table>";
  more.append(calls);box.append(more);
}
if(D.live)displayLive(D.live);
if(isP20){
  $("focus-groups").hidden=false;
  for(const c of ["音箱","入耳式耳机","游戏耳机","头戴式耳机","彩妆","护肤品","唇妆"]){
    if(!D.categories[c])continue;
    const rows=D.categories[c],line=el("tr"),name=el("td");
    name.append(button(c,()=>{
      $("category").value=c;$("focus").value="all";mode="design";filter();$("samples").scrollIntoView()
    }));
    line.append(name,el("td",rows[0].n+" 款"),el("td",rows.map(r=>Math.round(r.identified*r.n)).join(" → ")));
    for(const k of ["subject","design"]){
      const cell=el("td");
      cell.append(el("span",fmt("pct",rows[0][k])+" → "),el("b",fmt("pct",rows[1][k]),rows[1][k]>rows[0][k]?"pos":rows[1][k]<rows[0][k]?"neg":"neutral"));
      line.append(cell);
    }
    const supply=D.supply[c]||{}, count=new Map();
    for(const pair of D.pairs){
      if(pair.category!==c)continue;
      for(const hit of pair.sides[1].design_hits){
        if(hit.label!==c)count.set(hit.label,(count.get(hit.label)||0)+1);
      }
    }
    const cell=el("td");
    if(count.size){
      const cross=[...count].map(([category,n])=>category+" × "+n).join("、");
      cell.append(button(cross,()=>{
        $("category").value=c;$("focus").value="cross";mode="design";filter();$("samples").scrollIntoView()
      }));
    }else cell.textContent="—";
    line.append(el("td",supply.subject?.products||0),el("td",(supply.design?.products||0)+" / "+(supply.design?.assets||0)),cell);
    $("focus-table").append(line);
  }
}

if(D.stage21){
  const t=D.stage21, n=t.reviews.replaced||0, r=t.reviews.retained||0, v=t.diversity;
  $("review21").hidden=false;
  $("other21").href=t.blind?"../dev-report/report.html":"../blind-report/report.html";
  $("other21").textContent=t.blind?"查看原 100 款回归 →":"查看 42 款盲测 →";
  document.querySelector(".eyebrow").textContent="STAGE 21   /   "+(t.blind?"BLIND · 42":"REGRESSION · 100");
  document.title=document.querySelector("h1").textContent=t.blind?"商业设计独立盲测":"商品套图百款回归";
  $("method-pair").textContent=(t.blind?
    "同一批本地目录中另取 21 类各 2 款，冻结后不参与调参。检索时同时隔离 42 款的同源素材与近重复图，每类样本很少。":
    "原 100 款曾用于调试。A 复用已封存的第二十阶段离线结果，B 在相同输入上重跑。")+
    "两版均用混合检索。B 同时引入新图库和本机多模态复评，无法单独归因。商业审美分与选图使用相同权重，不代表真人偏好。";
  $("outcome21").textContent="本机评审将场景、卖点和细节图与底图及分镜描述对照。"+(n+r)+" 套触发试排，采纳 "+n+" 套，保留原排版 "+r+" 套。两版最终有 "+t.changed+" 套成图文件变化。";
  function jump(value,id){
    $("focus").value=value;$("category").value=""; mode=value==="added"?"design":"shots";filter();
    if(id)choose(visible.findIndex(p=>p.id===id));
    $("samples").scrollIntoView();
  }
  for(const [k,label,count] of [["replaced","采纳返工",n],["retained","试排后保留",r],["passed","无需返工",t.reviews.passed||0],["added","命中新素材",t.retrieved]]){
    $("focus").add(new Option(label,k));
    const b=button(label+"　"+count,()=>jump(k));b.disabled=!count;$("decisions21").append(b);
  }
  const changes=D.pairs.filter(p=>p.audit?.status==="replaced"&&p.sides.every(x=>x.shots.length===4));
  const diff=p=>p.sides[1].aesthetic-p.sides[0].aesthetic;
  changes.sort((a,b)=>diff(b)-diff(a));
  for(const [idx,tag] of [[0,"升幅最高"],[Math.floor(changes.length/2),"中位样本"],[changes.length-1,"变化最小"]]){
    const pair=changes[idx];
    if(!pair||$(pair.id+"-ad"))continue;
    const j=pair.audit.target==="feature"?2:3,card=el("article"),grid=el("div",null,"gallery");
    card.id=pair.id+"-ad";
    card.append(el("h3",pair.id+" · "+pair.category+" · "+views[j]));
    pair.sides.forEach((s,i)=>{
      const shot=s.shots[j];
      grid.append(image(shot.image,pair.id+" · "+profiles[i]+" · "+views[j],(i?"优化后":"优化前")+" · "+shot.ad.toFixed(2)));
    });
    const line=el("div",null,"flex");
    line.append(el("small",(idx===changes.length-1?"最低变化":tag)+" · "+fmt("aesthetic",diff(pair),true)),button("查看套图",()=>jump("all",pair.id)));
    card.append(grid,line);$("edits").append(card);
  }
  const stats=v?"三张广告图两两比较，平均构图相关从 "+v.before.toFixed(3)+" 到 "+v.after.toFixed(3)+"，变化的 95% 区间为 "+v.ci95.map(x=>x.toFixed(3)).join(" 至 ")+"。相关降低 "+v.less+" 套，升高 "+v.more+" 套。":"";
  $("diversity21").textContent="上图按采纳返工样本的整套审美分变化排序。单图下方为该图审美分。"+stats+"复核采用 8 × 8 边缘分布，相关低表示布局差异大。布局变化不能直接衡量创意优劣。";
  $("gallery21").textContent="展开 "+t.assets+" 张新增商业参考图 · "+t.products+" 款商品 · "+Object.keys(t.categories).length+" 类";
  for(const x of D.newArt)$("newArt").append(image(x.image,x.category+" · 品牌参考",x.category+" · 初筛 "+x.score.toFixed(2)));
}
