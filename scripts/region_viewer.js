const node=(name,attrs)=>{
 const n=document.createElementNS('http://www.w3.org/2000/svg',name);
 for(const [k,v] of Object.entries(attrs))n.setAttribute(k,v);
 return n;
};
function box(svg,[x,y,r,b],color,dashed=false){
 svg.append(node('rect',{x,y,width:r-x,height:b-y,fill:'none',stroke:color,'stroke-width':2,
 'vector-effect':'non-scaling-stroke','stroke-dasharray':dashed?'7 5':'none'}));
}
function landmarks(svg,pts,scale){
 const edges=[[0,1],[0,2],[1,3],[2,4],[5,6],[5,7],[6,8],[7,9],[8,10],[5,11],[6,12],[11,12],[11,13],[12,14],[13,15],[14,16]];
 const ok=i=>pts[i][2]>=s.policy.min_keypoint;
 for(const [a,b] of edges)if(ok(a)&&ok(b))svg.append(node('line',{x1:pts[a][0],y1:pts[a][1],x2:pts[b][0],y2:pts[b][1],stroke:'#29f1c1','stroke-width':2,'vector-effect':'non-scaling-stroke'}));
 pts.forEach(([cx,cy],i)=>{if(ok(i))svg.append(node('circle',{cx,cy,r:scale/115,fill:'#49ffbf',stroke:'#153530','stroke-width':scale/500}))});
}
function display(){
 const key=el('group').value,e=data.cohorts[key][el('case').selectedIndex],f=data.frames[e.row],id=e.detection;
 const w=f.width,h=f.height;
 let person;
 if(id===null){
  const [x,y,bw,bh]=f.refs[e.person];person=[(x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h];
 }else person=f.boxes[id].slice(2);
 const [x,y,r,b]=person,side=Math.max(70,r-x,b-y)*1.25;
 const view=el('zoom').checked?[(x+r-side)/2,(y+b-side)/2,side,side]:[0,0,w,h];
 el('panels').replaceChildren();
 el('description').textContent='Row '+e.row+' · '+pretty(e.item)+' · '+(key.startsWith('changes')?'Changed state':'Provisional review')+' · '+pretty(e.expected||'unreviewed');
 if(f.segment){
  const status=key==='changes'||key==='obstructions'?'Link review':(key==='focus'?'Joint review':'Review')+' · '+pretty(e.expected);
  el('description').textContent='Row '+e.row+' · '+pretty(e.item)+' · '+status;
 }
 if(f.selective){
  const reasons=f.selective.routing.reasons.map(pretty);
  el('route').textContent=reasons.length?'Mask pass · '+reasons.join(' + ')+'. Yellow line = possible obstruction.':'Geometry only · No mask pass requested.';
 }
 if(e.reference!==undefined){
  el('description').textContent='Row '+e.row+' · '+pretty(e.item)+' · Compare the proposed owner (white) with the reviewed person (cyan).';
 }
 el('skeleton').closest('label').hidden=!modes(key).some(([mode])=>mode.includes('pose'));
 for(const [mode,label] of modes(key)){
  const panel=document.createElement('article'),title=document.createElement('h3'),desc=document.createElement('p');
  const svg=node('svg',{viewBox:view.join(' ')});
  svg.append(node('image',{width:w,height:h,href:f.image}));
  const masks=f[mode].masks, match=masks?.matches[id];
  if(match!==undefined && el('mask').checked){
   svg.append(node('image',{width:w,height:h,href:'overlays/'+e.row+'-'+match+'.png',opacity:0.45}));
  }
  const check=f[mode].reviews.find(r=>r.person_detection_id===id)?.[e.item];
  title.textContent=label+' · '+(check?pretty(check.state):'missed person');
  box(svg,person,'white');
  if(e.reference!==undefined){
   const [x,y,bw,bh]=f.refs[e.reference];
   box(svg,[(x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h],'#36e2ff',true);
  }
  if(check){
   box(svg,check.region,'#ffe798',true);
   const poseIndex=f[mode].pose_matches?.[id];
   if(poseIndex!==undefined&&el('skeleton').checked)landmarks(svg,f.poses[poseIndex].points,Math.max(view[2],view[3]));
   const cues=[...check.evidence_ids,...check.withheld_ids].map(j=>{
     const [c,v,...xy]=f.boxes[j];
     box(svg,xy,check.evidence_ids.includes(j)?'#ff8e24':'#dc8cff');
     const line=f[mode].routing?.lines[j];
     if(line){
       const [x1,y1,x2,y2]=line;
       svg.append(node('line',{x1,y1,x2,y2,stroke:'#ffed38','stroke-width':3,'vector-effect':'non-scaling-stroke'}));
     }
     const support=match===undefined?'':' / '+(masks.support[j][match]*100).toFixed(0)+'% inside';
     return ['person','helmet','vest','no_helmet','no_vest'][c]+' '+(v*100).toFixed(1)+'%'+support;
   });
   desc.textContent='P'+id+' · '+(check.region_source||'geometry')+' · '+pretty(check.reason_code)+(check.signal==='crowding'?' (overlap)':'')+' · '+(cues.join(', ')||'no linked cue');
   if(masks && match===undefined)desc.textContent+=' · no mask match';
  }else desc.textContent='Reference only. No assessment for a missed person.';
  panel.append(title,svg,desc);el('panels').append(panel);
 }
}
function populate(){
 const entries=data.cohorts[el('group').value];el('case').replaceChildren();
 entries.forEach((e,i)=>el('case').add(new Option((i+1)+' · Row '+e.row+' · '+(e.item==='helmet'?'Helmet':'Clothing'),i)));
 display();
}
for(const option of el('group').options)option.disabled=!data.cohorts[option.value].length;
el('group').value=Array.from(el('group').options).find(o=>!o.disabled).value;
el('group').onchange=populate;
for(const id of ['case','zoom','skeleton'])el(id).onchange=display;
if(el('mask'))el('mask').onchange=display;
for(const [id,step] of [['prev',-1],['next',1]])el(id).onclick=()=>{
 const menu=el('case');menu.selectedIndex=(menu.selectedIndex+menu.length+step)%menu.length;display();
};
populate();
