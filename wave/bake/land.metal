constant float PI=3.14159265;
constant float3 SUN=float3(.43208,.6811,-.5911),POWER=float3(6.314,5.974,5.481),AMB=float3(2.412,3.112,4.302);
uint h1(uint2 p){p=p*uint2(1664525u,1013904223u)+uint2(977u,3571u);uint v=p.x^(p.y*2654435769u);v^=v>>15;v*=2246822519u;v^=v>>13;v*=3266489917u;return v^(v>>16);}
float4 hash(int2 c,uint s){uint a=h1(uint2(c+65536)+s*uint2(7919u,104729u));uint b=h1(uint2(a,s+11u));uint d=h1(uint2(b,a));uint e=h1(uint2(d,b));return float4(a&0xffffff,b&0xffffff,d&0xffffff,e&0xffffff)/16777216.0f;}
float noise(float2 p){float2 i=floor(p),f=p-i;f=f*f*f*(f*(f*6-15)+10);int2 c=int2(i);
  return mix(mix(hash(c,1).x,hash(c+int2(1,0),1).x,f.x),mix(hash(c+int2(0,1),1).x,hash(c+int2(1,1),1).x,f.x),f.y);}
float fbm(float2 p,int n){float v=0,a=.5;for(int i=0;i<n;i++){v+=a*noise(p);p=float2(1.6f*p.x+1.2f*p.y,-1.2f*p.x+1.6f*p.y)+17.3f;a*=.5f;}return v/(1-2*a*.5f);}
struct Land{
  const device float*H;const device float*A;float2 origin;float2 turn;
  float2 px(float2 p)const{return origin+float2(p.x*turn.x-p.y*turn.y,p.x*turn.y+p.y*turn.x)/6.9044558f;}
  float at(const device float*T,float2 q)const{q=clamp(q,1.0f,5117.0f);int2 i=int2(q);float2 f=q-float2(i);int k=i.y*5120+i.x;
    return mix(mix(T[k],T[k+1],f.x),mix(T[k+5120],T[k+5121],f.x),f.y);}
  float base(float2 p,float fine)const{
    float r=length(p);
    float w=smoothstep(700.0f,4200.0f,r);
    float h=at(H,px(p))*w;
    if(fine>0&&r>2500){
      float rough=smoothstep(60.0f,700.0f,h);
      float n=0,a=1;float2 q=p*.012f;
      for(int i=0;i<5;i++){n+=a*(1-abs(2*noise(q)-1));q=float2(1.6f*q.x+1.2f*q.y,-1.2f*q.x+1.6f*q.y)+9.1f;a*=.5f;}
      h+=(n-1.0f)*15*rough;
    }
    h+=smoothstep(200.0f,1200.0f,r)*(fbm(p*.0016f,3)-.42f)*34;
    return h;}
  float woods(float2 p)const{
    float r=length(p);
    float m=smoothstep(.46f,.56f,fbm(p*.0042f+31.7f,3)+.13f*smoothstep(900.0f,2600.0f,r)-.02f);
    return m*smoothstep(380.0f,620.0f,r);}
  float tree(float2 p,thread float4&id)const{
    float best=0;int2 c=int2(floor(p/6.5f));
    for(int j=-1;j<=1;j++)for(int i=-1;i<=1;i++){
      int2 k=c+int2(i,j);float4 r=hash(k,7);
      float2 o=(float2(k)+.15f+.7f*r.xy)*6.5f;
      if(r.z>woods(o)) continue;
      float t=mix(8.0f,23.0f,r.w*r.w*.7f+.3f*r.x),R=t*mix(.15f,.21f,r.y);
      float2 d=p-o;float l=length(d);
      if(l>R*1.2f) continue;
      float ang=atan2(d.y,d.x);
      float edge=1+.20f*sin(ang*5+r.x*40)+.16f*sin(ang*11+r.y*70+l*5);
      float f=1-l/(R*edge);
      if(f<=0) continue;
      float tiers=t*.42f;
      float y=t*(f+.035f*sin(f*tiers*6.28f)*(1-f));
      if(y>best){best=y;id=float4(r.x,r.w,f,length(d)/R);}
    }
    return best;}
};
struct Hit{float t;float tree;float4 id;};
Hit march(thread const Land&L,float3 o,float3 d,float tmax,float px,float start){
  float t=start,last=start;Hit h={-1,0,float4(0)};
  for(int i=0;i<7000&&t<tmax;i++){
    float3 p=o+d*t;float r=length(p.xz);
    if(p.y>2350&&d.y>0) break;
    float g=L.base(p.xz,t<24000?1:0),y=p.y-g;
    bool near=r<3400;float canopy=near?25:0;
    float tr=0;float4 id=float4(0);
    if(near&&y<canopy&&r>230) tr=L.tree(p.xz,id);
    if(y<tr){
      float a=last,b=t;
      for(int k=0;k<9;k++){float m=(a+b)*.5f;float3 q=o+d*m;float4 j=float4(0);float v=q.y-L.base(q.xz,1);float w=near&&v<canopy?L.tree(q.xz,j):0;
        if(v<w){b=m;tr=w;id=j;}else a=m;}
      h.t=b;h.tree=tr;h.id=id;return h;
    }
    last=t;
    float s=(y-canopy)*.42f;
    if(near) s=y<canopy&&r>230?max(.45f,min(t*px*1.2f,1.6f)):max(s,.6f+.002f*t);
    else s=max(s,t*px*.75f);
    t+=s;
  }
  return h;}
float shade(thread const Land&L,float3 p,float far){
  float s=1;float t=far<3400?1.0f:12.0f;
  for(int i=0;i<90;i++){
    float3 q=p+SUN*t;if(q.y>2350) break;
    float y=q.y-L.base(q.xz,0);
    if(length(q.xz)<3400&&y<25){float4 id=float4(0);float w=length(q.xz)>230?L.tree(q.xz,id):0;if(y<w) return 0;}
    s=min(s,.5f+18*y/t);if(s<=0) return 0;
    t+=far<3400&&t<40?1.1f:max(8.0f,y*.5f+t*.03f);
  }
  return smoothstep(0.0f,1.0f,s);}
float3 dome(const device float*S,float3 d){
  float u=(atan2(d.x,-d.z)/(2*PI)+.5f)*8192-.5f,v=clamp(acos(clamp(d.y,0.0f,1.0f))/PI*4096-.5f,0.0f,2045.0f);
  int x=int(floor(u)),y=int(v);float fx=u-x,fy=v-y;float3 c=0;
  for(int k=0;k<4;k++){int i=((x+(k&1))&8191)+(y+(k>>1))*8192;c+=float3(S[i*3],S[i*3+1],S[i*3+2])*((k&1)?fx:1-fx)*((k>>1)?fy:1-fy);}
  float l=dot(c,float3(.2126f,.7152f,.0722f));c=max(0.0f,l+1.28f*(c-l))*float3(1.42f,1.55f,1.72f);
  return c;}
float3 surface(thread const Land&L,float3 p,float3 d,Hit h,float px){
  float2 q=p.xz;float r=length(q);
  float e=max(.35f,h.t*px*.9f);
  if(r>3400) e=max(e,5.0f);
  float3 n;float hx,hz;
  if(h.tree>0){float4 j;hx=(L.base(q+float2(.35f,0),0)+L.tree(q+float2(.35f,0),j)-L.base(q-float2(.35f,0),0)-L.tree(q-float2(.35f,0),j))/.7f;
    hz=(L.base(q+float2(0,.35f),0)+L.tree(q+float2(0,.35f),j)-L.base(q-float2(0,.35f),0)-L.tree(q-float2(0,.35f),j))/.7f;hx=clamp(hx,-3.0f,3.0f);hz=clamp(hz,-3.0f,3.0f);}
  else{hx=(L.base(q+float2(e,0),1)-L.base(q-float2(e,0),1))/(2*e);hz=(L.base(q+float2(0,e),1)-L.base(q-float2(0,e),1))/(2*e);}
  n=normalize(float3(-hx,1,-hz));
  float sun=max(0.0f,dot(n,SUN))*shade(L,p+n*.3f,r);
  float ao=1;float3 a;
  float v=fbm(q*.0031f,4),fine=fbm(q*.06f,4);
  float3 meadow=mix(float3(.085f,.150f,.032f),float3(.165f,.190f,.055f),smoothstep(.35f,.75f,v))*(.75f+.5f*fine);
  if(h.tree>0){
    a=mix(float3(.034f,.082f,.034f),float3(.075f,.120f,.040f),h.id.x)*(.6f+.8f*h.id.z);
    if(h.id.y>.9f) a=float3(.075f,.115f,.030f);
    ao=.35f+.65f*h.id.z;
    sun=sun*.75f+.10f*shade(L,p+float3(0,1,0),r);
  }else if(r<3400){a=meadow;ao=1-.55f*L.woods(q);}
  else{
    float alt=L.at(L.H,L.px(q)),steep=length(float2(hx,hz));
    float wide=fbm(q*.0011f+5.0f,4);
    float3 rock=mix(float3(.22f,.20f,.19f),float3(.40f,.36f,.32f),smoothstep(.3f,.7f,fbm(float2(p.y*.018f+wide*5,q.x*.002f+q.y*.002f),4)))*(.7f+.6f*fbm(q*.02f,4));
    float forest=(1-smoothstep(780.0f,1050.0f,alt+260*(wide-.5f)))*(1-smoothstep(.75f,1.15f,steep))*smoothstep(.30f,.42f,fbm(q*.0022f+31.7f,4)+.30f*smoothstep(20.0f,200.0f,alt));
    float snow=smoothstep(780.0f,1250.0f,alt+600*(wide-.5f)+90*(fine-.5f))*(1-smoothstep(1.15f,1.75f,steep+.35f*(fbm(q*.009f,3)-.5f)));
    float scree=smoothstep(.35f,.8f,steep)+smoothstep(500.0f,1000.0f,alt);
    a=mix(meadow,rock,clamp(scree,0.0f,1.0f));
    a=mix(a,float3(.034f,.066f,.032f)*(.6f+.8f*noise(q*.07f)),forest);
    a=mix(a,float3(.86f,.89f,.93f),snow);
    ao=clamp(1+(alt-L.at(L.A,L.px(q)))*.0024f,.35f,1.15f);
  }
  return a/PI*(POWER*sun+AMB*(.5f+.5f*n.y)*ao+POWER*.10f*SUN.y*(1-n.y*.7f)*ao);}
// main
  uint2 g=thread_position_in_grid.xy;int row=int(g.y)+int(view[0]);
  Land L={H,A,float2(view[1],view[2]),float2(view[3],view[4])};
  float W=view[5],rows=view[6],below=view[7],lift=view[8];int S=int(view[9]);
  float px=2*PI/W;float3 sum=0;float cover=0;
  for(int s=0;s<S;s++){
    float2 j=(S==1)?float2(.5f):float2((s&1)+.5f,(s>>1)+.5f)*float2(.5f,2.0f/S);
    if(S>1) j=fract(j+hash(int2(g.x,row),s+3).xy*.35f);
    float az=((g.x+j.x)/W-.5f)*2*PI,y=row+j.y,el;
    float up=rows-below;
    if(y>up) el=-(y-up)/below*6;
    else{float k=1-y/up;el=90*(.786f*k+.214f*k*k);}
    el*=PI/180;
    float3 d=float3(cos(el)*sin(az),sin(el),-cos(el)*cos(az)),o=float3(0,lift,0);
    float3 back=dome(sky,d);
    float3 c=back;
    if(el<.42f){
      Hit h=march(L,o,d,30000,px,40);
      if(h.t<0&&el<0) h.t=30000;
      if(h.t>0){
        float3 p=o+d*h.t;
        c=surface(L,p,d,h,px);
        float3 T=exp(-h.t*float3(1.5f,2.5f,4.2f)*1e-5f);
        float mist=exp(-max(0.0f,p.y-20)/90)*(1-exp(-max(0.0f,h.t-900)*1.1e-4f))*.12f;
        float3 air=dome(sky,normalize(float3(d.x,.05f,d.z)));
        c=c*T+air*.92f*(1-T);
        c=mix(c,air,mist);
      }
    }
    sum+=c;
  }
  sum/=S;uint k=(g.y*uint(W)+g.x)*3;out[k]=sum.x;out[k+1]=sum.y;out[k+2]=sum.z;
