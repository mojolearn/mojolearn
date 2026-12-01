"""Endpoint obligations from the 2026-10-27 gap audit, plus the Sequential layer methods added 2026-11-22
and the Sequential losses added 2026-11-23 (rows whose `reason` says so); not execution evidence.
The three Mamba3Block owned-weights methods were dropped on 2026-11-25 (deleted by lane/owned-weights-deletion).
The 13 rows of the removed SambaConfig, SambaStack, SambaInference, ParallelNeuralTrainer and SmallMLPTrainer were
dropped from the payload on 2026-12-01 (lane cov-neural; docs/TOMBSTONES.md SAMBA and SMALL_MLP_TRAINER)."""
import base64, json, zlib
_PAYLOAD = (
    'c-rl~ZFA$elA!xnI_lHii8CIHdOvsWY`9#mJ{4WAuC_eYXJcc7K~s>-E{ar>l*{go{qGBsk|;_P2$GqJwC{X5eaZp|;K@X0;{AXA'
    '?{|*xIkAY}{r!KwTZMmwzHp-8;_B|homfU9j=eB=_qT&zd@qpywO8R>_(#e9*Wcc`kHY<)eoOv;5zN=27bNfge(u8;w!IXIlO&P%'
    'ut|h%%aX*ia5qW%xxc>)!sI6>mX(XeT>kXk3+Cy^MDiG>|Ms0gY|9Fq#CsC92;`@Be+$<#aYYI1&4cf`=W8XCM8b*F8U!2P|J%D*'
    'eqbX%`fd}fob@`Z%a2D93Hhh>i>yrWZ~IUETSn$${qpz0;PT!7`I}k3vhDWTiJVmoNA_L*L0cwv=1$_++Z3+j`|ozxO9c}F9}cI+'
    'fyZtrYYE5N^<_>^qOGL7D-9X2cwRd}`W-uGmBQ|g&1-jzsNM40iHNGH6YBQ1{8FV-{QZH7{-@h3O`I|%BO{#Fo5c7w1H{;h!V#;n'
    'p3R8GrijIq#6}h%v6W;0UCLXF*E$N<B1&E~yWhdLk&rl%C(H0wYd-}uQCg?D^F9pY<T~?g3r|EP2O)x3tR8$(l}?N1Nj5(At*Yht'
    '#*Uo#T)18qEi5*Ho8&$a$_Ci?cQ-e)eRr=aih_I*5haljaTX9=PDh-iz}IPEbpy2rBNqVlP~b@QRk1&Xy7zjl)Ey<_SV&g34CMFU'
    'ZWnVvi(^}fliH<nu`b8;V%ZK)!WyX*$(jgdpNpO2J#03a-z8$r-rPgO*Ru9R@XecgD7saa-qNx3RHXTvc_>kIvGNPYP4pS(sV`(9'
    '-dth<ABVoPXE(puU#{*yeY@G?JT9%8=(Zu<NIu)K_;VuySJ>e?@m87nKme!*Z4=0*hyIh8+u7`{z4u?5P7jh+nn1;2898%Z3TfI4'
    'KXm4HTA;A!o|`}##R?@lEv*_%)(m(hnyCGMV|W~UAQHNo{?`~CnaY{dw($rU*=9weXGJ-rxU3#<?=)`Sn}Vt{?yFL)mPC#hc)>FN'
    'MH9@b-5}2kWVL-?GScga;lm%oO-{>dJPus3<A*YE%Q}Jg*M0%B$!KlWu`lj8?3V)uH4~#S7-ipx?Ig74;>mLb3Coirseq1qgg_tV'
    'n1&SRwm>qN1loxg6`#ea8ybTH9rnifKr<Ug*w>HBqteYuj|gRK??(g9ljHf$gHOlxOyN|Jha)n`r2eU*Oe&<KOG>0v9_pk-GMoe&'
    'iZ}OgmZ#nX1U%0E1RrNi8rH`K!usJQK_{n;nT&)>mjeonVom6I%EgfdO9XMJY;0(6=V8z>9u`KWjh1><b@lssioa`P{Qb4f8vPDB'
    'Z3M)S-^|hP<WomLC^?VMe<vTH13~2*QT|RIQUW367ghdF9#%r3WEWZfP99nUq2v}6{Z1YgInUa-oM)zcB+^EZZ;@z7j^hRi9BwuH'
    'BN}q!v^xTaSKTU3GhW7*`Wr&38*;4E3S2!czlNc2Y43U{=ek&U3H%Q3{G-(nj%p3Hv(*iP`~<V5c8?&?BofaRG1}R_qwgC5IT}p~'
    'LB_}+V}l?k{d$nM&T|Wp`&@>)aZzg{-MA|>KHV4(q*gZu18KY)BZ5?S<GGg>fBooLGe-_Ew9mYq<YRQe>a<NHN37sbN&}XT`+|58'
    'Mk~l5`6xg>E{B9>p`wBCmX8l%l%MSBj|Vh#)5+t7kX4R^9M7+0{|q+>Ug%sgW+6{6=^!&b0*GZEY7POyv1NVk44Q8HlV^*C7kJ6b'
    'SLw5zrIQ@r{^a_bIK9BADxH>OPV@2cft78?_kjkGr#@^Q3Fzsh3Qt*-LPGo?l-pvH_@{#bFZ_J%JX#k}+j#>r;Oq~;rO@6VESG+`'
    '5>b}_Iv0Z%EUTq+Caso)s`K*k4QDyv`v(pp$X5lh@E2bvL;vW>FGlX;%YKQlKN@frLX0Yen2QjU2crxNflJgxBnxXY;VTQiArz{o'
    'P=`^5Wx_e6LXk@Qu*#R^r@4dWXIXwS`*Y*S59raa&dVoMI@30aPzeDm(zJ4u+2rm()w>H2sG*o=`|H)+)$Po_y}7^oaCLvBZ<A3}'
    'vY2a_3pZS?w{yi)TKz;Zy0SsO{QA6;$)$rn=nWOnqsV#DL!73RcGOA#3u!>#<zK9#cvxB$#H{jNuXawGm2HCT!()=aifG}u(jS0t'
    '>8r<fS~@<&OGt<hVd#^o+P*MsNaNlV6w+p~5D^`wqBwMI>W?8oi9g98ZHq$JBx?c*NZJT55i2rEhvng;0yXbmLfGZ@g<(S)O+od^'
    '7XcZgU0L{uKs{U_$Or|3rlXB5NI){q-nev-4vItfZX-ZVa-wCvryd{Dz9?)!lOCY^U--^4CXB%k%R|>B$PwNm3Rkx8fnGVIz;sX='
    'Hm1P{P@h&_KmsT)2feFZsx)Ymgbm(%+NI_*=en;y#Vl(}SbUdkfa$3hX<E`lSa`gj6;r6{6-OXI2gm*#`N{0fvHY0x7#<kk7wn+b'
    'P5FwQEbRVKR#%%|mYS7i%j-{M+1kKbgpqI^(0IcB=j`UUB8DgmKxA~#J(H|m+1z>`o)>FR0I6-Yo}djq)`ks~p3<=8XE=MB$JlnM'
    'sSi)?YYBWrZF*VH#%jdIGQ`HBW%J%yF1=t`_paS(G98pBx!Cy8s%E46Q)1R4PGmrtgc05;-_s%pSXVshHNNb##2({gk4<9l@v$sy'
    'gD5OhqYS2q;hTFekU+~Ps;i5rLG#^H3N4A&yGgedsd>QhBvk`}@Ou%qqRmv{3<+muu?*ttq&lGtIdTSZ3?_1oFopy<_ZWus$zw|J'
    '#^V=6?VgT@Odzw5U5vkU{N9N@_q`vw-!&2Mk`vEW9n=&0uBpj*g25-d0vDdp?z6Ov#$%=3Ox(vWVYJem3qDA1gi=vkXiUn}v-^Ur'
    'hL|j)m@INkFCzAw;AdwOr~ke6p3~c?N`7LM|LtsAJ-n5984a+`aUd9HnH2$(bKW=-sJtPk*R#fa<-vHAfZ0cC1`B3o0zQB^zJ^>i'
    'f}rac*5!z?3^<Q3Fl5wWn2}fK&YLgG^6|Yu{x|D${!y|fqRDcw^WD4Vl6h=ozU&<VBycVBj|?2z%4d%(coJ>3QK`525P%CypR>wG'
    'nC7(`b6=PIcCvqor=2N>K))@&RH^LRC&krU??n`ZvMle*dp)Q{dOimEpbZq}xC1it_nowarM%;$3lUy-nZT)1VF%?fG`mP+I7L#b'
    '?Ks!|BTZ%d;ZhbEJ~)tePBtNb!^c}xA2T{%2V%-SwP){u8QNXfLshwKRD@$BkHPjj9ZZ}f<tWz+oG5+AuN3*DS)<UEIMSQniZoih'
    'cd7aK=YuxlduK$TSdU<2mLR(!)R+0I&$()Nb|B2B8f=Y}!+%8L%%TG{!s^%n5innijK;dg9>>B>Z&mx{R>*vnw|gF^(IZ~U!^k!t'
    'x0k>|(;()u&;&}jdLn%^;(?pV3sDrvCu8%-`Oes)SQYiij)=L*r8#`HR<H9=A!fYt1}cK~D{gCXAAT3XNl=*V{#s6=C53|w7wPq{'
    'a{(We?7v&Zw%n)=U<(S_Ip@A{koH5m;R*}q{_Av5N6JIM*ic0%LxA*OXookB3ZMhqADIN3-KMqhd=Vq8O&ork5a{L9G|=p0_QOkp'
    'hP7M*9b9W-Qd^%w*Lm3ZPV{2O;U;ngmN__A5T#jAL<85?dbc;pbZq7w(mE5&H8eqkHh}&5d1hZ<eg52J2-}@c)m{G9v=0P}*TgIi'
    'E%kE~O=x++lZawLq+V5}(W%&EI)Z`5c4`_)+m!EYTszCi`4r5>vmU>Fay}NnXaR-c@5amEi;Q5L3MF&4M{`uS&9w){b`}y`<CGJS'
    '?Ex~L?*c>EdaCPM{`Db}{bgQU1#<mO6LD2mMh3C6WhBNCnrZXc*$ZUDd|!HE=pByTxhgk1!oy>1KoK>x#+X7wHg_ij3dM?>8G4gm'
    'kCZ59w}pV5kqaX+wWiH%B9>v49%s?qXj;m_$jcwLgT%Ra184q-LThBG3dL;33s9{ZZb$42^3@$zz-8U5352@AW_4%*8>H&kLT8X{'
    'XCqOeDmTksKg$0Te}6eXwdwfF;x{eS+r)glcF{6?hYe1V?|>2(tJ-pcW0fu<-M?V};iV^Q;Z^hG`*;N1?PqLnwe~aPIkhNJvVCO('
    'T0>Rad9HWo^>07S%Ga7Wfwu_#c{zm^;DZc&jA^-@_y!f3E3=UR9NiX+;K-=?MqS9%)r-M0l`mGZNxGrzK?Xi%;jk4HW}y=`2Gb%f'
    'd8ubbIzeG(3E>o~>6Az(imz`%1QT@4d`KtKyk<jiDJmyJx>027lrf2_XF|esjU`Ba5m6v~O{9leq*r$4a~x;9`*0<(QoXw|Tds@Y'
    '<oFU7)@tM9z}kJ76jmP-)<d`n<}udZ_|n%2p;?xN2~7s$-U<y`>FboxYHZk(<|XfW(u=hh*gu4~d`uuc!E<_*xb4jYd*M6F^vn5Q'
    'A`#ot8-#A@FN;Ws(jPW!KXm3rU{k7NHR~t%+v11)2_)&%^KmC#t|J-g$-sgny$MjXdI#zF^K=S17(immThN=My`Obl0G&RKYHXyX'
    '56XH&HqxTEk<CcI85@Z}+8RKT=3yf(VjCHSaS{gGiC;Zjr7V0VUdt_^n0oEZZV^Vpbz;z)oc=kx`K>sUSrmYc?AeaRpBoXl!gllT'
    'X3qu=G5PV`5`dwM>M6v|F!`=tqrg<IVdo|Ox=y^6_m`MA!MV@G%`z6Pp|g!03G%RyP~ciy$c_}bTS;ie)UlHtk#e_{;7B#B<?Q`c'
    '6PPkNHw&4zfX+6y;KjopcE{A(61HH*-TJ{PosQjW0g$_`0|cnDav!el?u#>FS`f=w*jT%xmJnFH?(Eq1VicIlp4=U#xl_ZSw5m=E'
    '4^{Kr0OYvZLL4=$vxm(dyD#NnWeuU;wAVI<UBIz6h0r8xEnyduX6+ypswy)$un-lHwGjkYK&1_QKfAvAQh8<g_9rd6SyDa*an~q('
    'O9+n7;0<RG*yciZ<m4s4)RGQdj0!HM1~(xB$K)v%XnvC(5kJ0x45S5AM=+2)8DCulLbUZ&MIW4%{PxYg-ch}MYCax$Uw;ax+!B`I'
    'xoIdy2UFA1Z`E#OZ%d1>?E}^|wfSpFkM9Tsnx1m>AzUvV_ub23U(;!=%B*}0UUkc$j)x+FGdcL^46H&4Q-d3)!DpC+ZkQdl==XcH'
    '`e=A)LWXrriB;Cof5Dsg+I`+2P-{qPH*rpkm#Nk|ZX&e3OHy6k9pV1rC6BgD`6Lh-R~Kefk4KcS4NiztS=u3~1B(d^L(Ii6^e#!!'
    'CeAWFSPwq|cZB!29Fyi?G|)rbaCxUHC(FS=tJNLtu>cq~CL;l;wXiM&0T`xyh5@Kd$8=12i~$g7Y7YS*Xr{sWT&$Bv&@-CZdVco5'
    'cKqn9MQJRsD~^b8#V&)v<s~g)PD3n2&D9=ZL2%s-dGs&mYWeWOaY3)%)AJvhqFUDxosRMtmSTGTAz?JdZA^-3NqdAIitB(B(+ViZ'
    'qq26g3QqL$IsLa6EKB<w@@rwk*h>>tCDxL}Nj5&i)~e>?uil%1&g;rlaP-ZukTxU-)F+ugd~Wq3Gl?|%*5#0$G}vA#O4C7<w|#$z'
    '!gaVwG_UB{r%pFrqTEw`2GqWmz?bs$M#{;am%v$h?*0__{iAd^dZ4Ou^6`n4?V@mtz(7rJc0=HJu<<R)+F19tHZ)VdTjCJ4R=qtA'
    'm@waMbC`scTj=tF8-rzOR;jINOKLo9r%9995*&8}No^NfV&rZG$&8=wzH3fLA&3q^G(lt7o{=AUXu^iA$s#)7(1aCRyF_%H;l`Ib'
    '?zvyGi?K^DGRpsEpYRXUXkpza=VQPQTZwPSP?_@W-O!NLog5W1^y25Uy{%Zohn>Kf#-aZtqW$X~{r<=pTD}Kn!DzQWG+Wf*`kM}X'
    'nW`E7>u(H=a@JNtvy8{~6&PnQ*qY`U4>q)sc6Sf4wztxq;TCHaIjGtf&`3ZdYPI}!BBGAwx-<4|@ufOtesZ89?|W-m{!Q>C{4n1r'
    's=>9KiIFuvY7L1+h9HP^Bh2mfhw{pM?VT{d2&<NN2V)wZW}heS0#dmf6$TKmeK!PJr`~k~2sPU7phNA)$0Zr+$)n3YHq$I*v12EF'
    '$~H!2dR&qz>v-8iXUcVZ5rrL4ZZ5i6J&5^ScjwkVwTyt$b~cK9?5qN{YI<|~{^rAnPhWmMzTWMi$SRWihIB$G_ASibm>pw~V-h>U'
    '0MiT_yTCGdMifJ<dSeu=igTH3a%y=rsay;cFm?FXlE@+oS82!~!&W({o+HG>Ck0R`ka7;EB`&^`V8C{2h(V9<iX=2W<+@}`dPykb'
    'l_$>yJ-If!`RzD@I4p-Mgy<>m*u8mPi^yBaT08#zkMOgQLEuLri;Bd@Nc^csQT+`*;YLkc!Q2HEQ<G5%9Loyz4PvRmzR1s4_r_+`'
    'SO4;bmJyBO`h~ZovZ<GqDHryW<8K7=%>d<s%qsBIu>Iv5S7FLPGuk5JpWO?RDWw~3f&^LnD@rrl1tx~O!0twdY^j#w>W88rv*49W'
    'z=YuSZ!GDAU2$ItA@l(gZEt$nNyp1#YOgzaOVNz}CX$v^Rr^NX5=XYv7Bs<$ax#O0fAfn_+A6fhRVaj-9R{)#&+$Ls>2fS`T=<dg'
    'K<*j|w}&Zr8=Cf7x+|!f)j=D&sbe;Q>;=pHM&Dj<*ng*kZ?+1<<WYOVts-MFKZH6pq?pM#ZA(X*v9kv`?e(ZQ=Hp)3W8f(se%b)T'
    ';h2(PoL3tK;{MwPC{Cu76y+E+nBzd)ecAxSF_~3_-ld#2qv`%+T$q!oYFEg!^hxQBXmRO|?jpf{$W@tA5Bq6GMvE1d?S~3~48k?K'
    'YS9fUz;)Z^(3`!Mn+pAyA9{1Qchf*uUfyjAI)^K$Y49s=pf-h{=Y7jm{b9sUAm*-RCbIlPhEA8m?af3+sCUT_Kch>YiA;~`j_0BZ'
    'hqp{CrO@oE?TUO1$5Zf+6_^9dVk~9q<sw7axs0PsJ#J(KJBKlpsrQeJ0OvJ+GWCFu5%ip1`FV40ll#Eb)H6Uvgu!7@YU-sRGr(C5'
    'NKHK^WClIU!KkVChCVuO5=K{n<G;jSta#w#D4`Dhauzlt(32*kA9*H(%<FCwP}I$DHX-B=?m<7?T>pCewc?fzL!>R`!=;p@xnAIb'
    'uk6a}J3cyb^6C0Y$v#h^2R%#6$Y}3cM_{cnKyow85IEadWDK^9O#&Kbr7igR>hAg<S_re0Y<hWKZ-PGF6cF2^n~=nm2Q-@!V|$(i'
    'l$h$&$j@Kzt^4r12-5QedgKmsT>N(}aGO95_|nV4=c%0tqeQbq{`WI<N|lD1Vf^{-KO3$imvZp2Po;KH*r|@-_}VQ5l4|?ak)$6w'
    'b30!Vgq=6qpD;Qp02$lC3pUaAea*`O9zebh0Yep)j-e|_L@hL{fK#>pHJkiB%)rTmKuz`PI*<<3IJ*yMjCJ0l14cH!1BzL5*U^C<'
    'XU74qgf)Jn3r4eE15fpoPQzKPoa)8J()$`m>9pXMvhZ;*$1TQpF=UMSx+4teYKKGyoy{vfppYBC(?bZH=W9Kn_}jeK^Ru&&isJ;g'
    '-g9~ni6+`o9!6HW+!hiu-5sAJn*q3bb#y0h{&j3xt8H5{Z9`VK2UK1U<h-mYE-$2~ppLlJJ_Lou&l*l}`7sWVFzj7Tgw&lU_^zHK'
    'O;koZNPW16Z1Whu4-2b>tsjZqRpZP1Mu5M(XBWQ677#`*&3T!B3a=e0^<rvk9K7}*fhkcjmXlsR+Z{8UqNvmE7|9=LBHIs_;MeJ<'
    '4an~-_7*RdHtu{KXc70coNsf+&@Q*0sD=|p;Wr+j@Z-7{4w2>Pa#WA<YZSV&@l97=&*f(4i%;7}=$fJ7vLDD`(blr6(6oIgk(eYH'
    'C$ODhZa+DZOy^>bd=y0zQeUp!{Vj;Yo(b~Of3KWq=>?8&``&lqdyio_$5<ggSCA>(V*|JujOQ_#j#PIXqcP<_-iK!1dE~#XP}60i'
    '>dagt5#mK?46?5!3?W{6#z4)-G(*8$t`BZl?vwL;HD(!jO}V{QzLSAyxRSN{L%12NCIUFl%+4yGw2sg!Bak(C;~Emt%42>b)r)OE'
    'N6y@nEqEV>aiV+4{c$EfihA4{unBWGOeVFi1D-BVyTZ^j`FJaH#p3lIE2f%F(QO&ufE^U8W}ps+l;f+Zn2L(;ba_35ipf&BsTPza'
    'w`Vq)`yG=nXL3iw_Q(;E8&MuRf<emaeM>U^YdXz-Hapv48p5+!cn~=aLtYg)jKI2W><qVd_ApOuX^hv2h_Y$Iaf4_Yj_qrSUtX2M'
    '#)t|Vvr*W|$b`c3_T>a>+Hj5LTyC~L9sZ7aEP|XI`s<;_$(w^Mw{~&nP+&Pd8S#46^R)y-uZJk7Xb7#tHwlKoz_Jd7;1%>AAKuTd'
    'ufCM-KXCm`oSxs`{iZ{7o0d%kRJ03yQv@_ZCWod$2tLjqV%N#8^|AUE9YeP3hOm06TrPxW%6JDF4As^f&i)~-^T+I=7CoT*<Vc%P'
    '-tC(5C`+=P$bFRmc&EQL<)A$vuh*p2$S>sS<3NlJK#Yw+RD?zU*gS|x<5r`ibXvemS@<~m;}+xldospsuId7X-1w@lPv1U%3g+Tj'
    '3*jy?8wK6ho<KD_kTSRv5{QuZwAgRZSKb8GjuP9D5?H~MF=ab+j3Y-Nc&$T6S^n4G8X?^#FYFttX;bvsUA>{afs<eV+V2lgahZ1q'
    'FyM3@LKj|UodTAEjZhSfvwwiqxH=Ef5+H9c0fVrMpSW}0dr3322U$27z{8f%7(objW{n{nvlD~Z8}u>ZaW;(bnpkHXJHq5`B;jy&'
    'F_g1rcxU_!<c!ofcHw2#D9+3n#FoG~8^Rf>5o`&NxAB`9Hhh5_iIr@a<9}7Y$a|DfO9rJZd@SX0lku%39b}}tZr|CT<k!pZ&}-a#'
    '3yQk(W`yBnz=AukOLg(NE8q7f<Sr>Bp5xn68F96}T#y-EA6P7yv%OpvUj)kc)<4Ce@1!X93;4xv`_s_JiM05a^YHPcCk=+#UPuel'
    '<Y1&dz^bLp?VgX_a%OL0F;G^MXER>Cf=bilWj1KB33j(jAzcwsRTR0(T2_yN$|CKhE%UD3N{dWdIbfk8&3AGG6u#aJ2NiTq$CF;Y'
    'h30xn>D7ZZc`?oFhsSu%6V$S{pZFvb1*@}Rh?*_amng2BKn5NDeD|9sJeic!05@+H{uD7NKW4L$5ENU?LV_ZVWT~=SMw@JGWQ!=u'
    'wzOj%v^!HACEY=9Fr=c(cS;dWck8ASlQ8hy?db{K%d$_iaWbXHEut~2Kpe3a)}FWLSt_+tXNe7(Yt=y;YcM5&%y~KhM|<mL1c1Oo'
    'p9xcHt$JWZpsmA88mO!XS+JbDjI)4nlUrXNmUpB$xcey)QC9I!tF`pKddEeNGw}%#j$1<!Ab=2r-F=WfRx1Km*8f~oKmzdeiB)Sl'
    '?P0TIHg?5Es(hpxhA7{`6*gSulfb{c_k#F?7rT*2yuU>GOn&->{9&r}+Uk>}I&wJ9#Kz86G#uT|lEcOtuW1<Px*;1d|B6?|2jej#'
    'QSh?p==7Bqog6+}<Bu)}wei0dGPxeoEGZxBo!6YgX18O6aHrDI<aqtYItWO+ThG$N-_`^cQ%r*?CdSn7L1JQZr6DjROLa`_moHzM'
    'g!)BtKIW-t0fmWb%?s_IOoe*Y#e-1D3Lh8<Z~6ET<~QQ@rb7z@VH#;IgsfnchQccm+u<g`xk|jM7$YP{6D*P}*FC^{vvR$oJwV1&'
    '@n8sBPr?84Wv9apAOEPz$jH%Dw2H*#fYUU10tKF8$zYDAgnAjHl8nug9Mkpi?IWS~-=*?skz7aNT13f<Cd;Gm)3cmTM^r2sdv-MQ'
    'S>xj&@dmQd!Q7jt{c`Tf>ISY<EG^WVKswRTe-iWjRa|@TaWvKVY}p93m3wbtkwR}3IUW!xc84H$``+b%%!aZKNWptPlhAY{nc9DD'
    'MD$`Oo-c^(Kt-wMEI_lH!z=PJjPFVBX$MEiBDe=a*e14zz{n-C$H1r=*muYH3PMrno~{{*c4zzg;!yZU!613E2tqM>d(Y|<b@x{h'
    'fkJh7fB>{R@z)W4B6NHa1;YOzg4oOEfQnxV)i0;fB7B&GPgHu;R{VIB3a-gG6%Oir+oaU_Tb5a@d;=~7C02)81hh?t3^@8b9vUXf'
    'ID!Dw;P$aYR*9SEweNU=?z~kw4>P}3w1v#Gb;HNp#6t7bFtXiv#-@12W_XTjLj?6@szn-o+MMpfK5QdVhsOa5eE;t+RkvN^B0RU{'
    '>{7Yq3=t{A?S06od;Lpus2RI4IQyXCz;Fn&k7c_v?ik13dGn=cKs8Ix%#r17Aai9Mkg+%<1I6rn_Mz=%b-BJx`dIL|9G$_0H^PC('
    '+|5AtUJXanj-l~sCLEO;BKZgQeiuUNT6^BlSGVuAkfsSQ7QVBLX%>}sMO9$S>I}7X)C_<hI&(X>%Fu@bXE(nc_r%lE0BBTb&$IM3'
    'e{MwJ3OigU-YV6a$t9H1NJa4GvZdg=xht6+mqtfy2-eNW6wHurjYm+V5*lNaP#B`w{cXc7sO2ndMnXp|As7sGXU8@$MS-b|O}oQH'
    '^ODURBP6*4GZt+hTfH1$GGx0Bf}@bCWe@<Eh`MN44W~6)*lbf-DF-WuLb?UND>&BPgmjB@SCV{O2^6*#o}>#v)_w$B73<tcCz6Jp'
    '2%Z8eeTefQ{P$kqL^YSi9VOJ_Tgt-6-5fU=-`~(dW_&9pDEEr1gU713S_nnJ>o!Vc>dLz)38AySg%X*+@(#+Z?3=99*3#c4(`LWT'
    'z{{)`jioW_*l-!z5*Wm7ED1JjFL)ABER6Wis<NpiV2xF`kdlaiw;9I*UvI>}M&a67X74KMLp{jE%Ss=%hRRZRCdhZv2M4Ko-UkG!'
    '!L2U9(9Ui69a#f(h<rD|07GuS3ns0{Oj=uKE?ty9=6x1k=Cf!CmGSJvj<?~2hFNbmJHa$<GNEv_H<;b<F*lY_cw3vw_b-X~>;%h='
    'vlO>drTyzLSa{1)z+d&do-9uCUHnVa9X`9K%Og#@`Y-2bSG5sls}D6p+g^upBFT6Oj%O-=o|tCo+n<7k%n`VvIjnuwi>xb%M2@%Z'
    '_|dV3BS2e_f6#su&-;#FRa_mzqMhCBz=Kpp+h5s_Qi9n78p^fE!y4R2yK}Hbg4s&;yc6x-rEDybZN>{3^+<xLFOZE}3Td#`VFbB1'
    'az`P~U(uARya@N=Ia_+2j0!>!67p7SKU=I*T`FQqLRp9v%e?cAFR*THt}4Wg4924oKN*N8$KN;!WbpUz+abq)$b`pz#Fap^!YVsY'
    '@#iG3p6ongz3)>8bu}ZwUf;T8D8lE|wAfkZJPW*y+sR{FR<`p%=B@BcRkblBtzmEc3Z!K}q|10OR6;u|r=lLF#5J+lifgCvCPcI='
    '+l*Ky7Q@(X5rr#UgXctE@+h--t{ra{3-7tgnfYOS#tNQR&`_ru^)2?|!?S?;QamF#<3@3GIeZ23lO@FLJK?^XrbIdH@e?K9+0^!Z'
    'P;YlNfy8<i!vJzW@nc6~>BR}8;XIjKIxNG`sCmq=*F>9Ozeog6|LE(clz+@{x*~Sc1rQ!1-P5`l8|U^JN-7a+w5Qk(KW@k@O_gRT'
    'ic5@rSpz4^R&)LQS3Ry#%xI556w~YsfMdsaj{q3Vnw<e~FroJdWS1&<5?l4Uwra;fXL!XvfgDI?M#n^2iFvqAemjlY+U*qRjCEUV'
    'sV>?2pmGW+jzbmN^k+S`G9@E(nKz5TUV`#tY%<}1*4Ru?pwMRXd26zoTg~qLvduElJ_hRdM|2oDZ?Wo5w!<b=S@`w08qhL<HtOqd'
    'yo_kpI2tnw&5^e;1p`}ePNBgvibWwnwg^WtpmL2%ArQ9?P3t26T@r25%trM^6KQNL4o}{emTtI@2AG${H8TZ(2bZzsH8w4f?w|eO'
    'MV|ZUi{#4pLw9%D>)ay?=kw@^<4kTw#`-)H0^`j`AXwMY*dK1Lf4%*B@`6tN`FR|{6gDd7nsu7V;FWY6ZnsR($*9*?UmC<mMv_?K'
    'Nhb{a4pmh@Di>wE7xk=HA|Vm2ees;X7l|vN!;*~4XWV}s@?m_p2%*6n^px8aUqtjJ^`3gDx2a{^l{UChyk%z<XmhLmL1C3JcTE7h'
    'Mlnd6n5w$^Oi4R*NhqcB<hcU*Er7#vXt7yJ7n_aBK6tSkc`Gk)g5)Z2{Fm6%9GRWX&SxxezJ(Nn0W`ii6FKQMS^12^;-%d*4i@f;'
    '`?4;T=LFHn%ktCRw)P*{UTHsE${K|a4yhQ<*TJw%dcB@WnV6LZCpjqBLeb;^J^NYDUNr+ss`o=9yv=xln3ETn)LNYF-QL<`n4?V0'
    'Vwr>1fL-zdf(a!gQLlgKg(K~VovL4H4I{lcvNy$6JwD4xs3eEO5jshF?TpQ8XTR1Z&AweXfGJZmGlgmW$wqO_VewsT2d1Z9Y;Q@='
    '<Xw9(eB!5k2F4m8&|$pK6G*$-@AceP;I0wVJ9ftHj?%a_g~i^u-BB91rt}yXw>uEy)*np}=<qjgcjk<nb_6V=UO8a4ou?(q<Iv@@'
    'D%o{jRI7UM*ix%t6I>i$Ajg5Ge1W_XGk!0S;}9EybxJ-jkmHb2UWm|$l;Ic1LFd>)>1Tf3B)%u2kB*y!<=X{{d$=nSYVkVB#wVVw'
    'YC3*kOAmZ5TrZoQUTgw)yM+XpcvTVL$hj#p-?0XkW~&Ds^b+74kweR%eQ2K6#DB?$2sf(-G2gx=P$XG7fwu_#`MI>(;yKC6%i32_'
    'pt1PI_%qwajUj~=d$^5?gzuhHGU=!{oQCP8b)MUFZS5o*Bja<@A`-&`#Sz7b_}g+?hB&Z9kC!QXJ$0x9MHX|5m=dt=?l5f5mU6o!'
    '80VN=gJa_wJnA<gtGth(Ds?+aaJrwQnt=hkOvj$_m=#SJ!)B(OP8e)1mx5<sc|KqHijhe<Fg?HzFP2tk`NPeV<LP?dEG;7wpVytl'
    'syD}!9!}o|Vu-8m<x<cnoq4^}vXuK#TTo-{!yvV-#%(p{#(K6Cf?Vq<(%TQS>dBw<2OY#R9UGgMHwN9_fiUAWJK3FF^QlM>jBIBV'
    'k%%g%4{twzz0QvbdE$5pY7?cK;zjZ!jJ_Ww)M9;@gHMM)YA}A+ry|VO(_<i4`g=0uu_@%S3FIS7iF`Zq3hRg$=`?}wGjK8@hpnZs'
    'Ap~?e8xUyRb@qb*H)rDkj$3IvoYjNVd+&$tcRh+ldc1pcwxWJWOR*PW^uvkfniuFCwx=V$^h^6Y=!dF{8M;BlGOO>xhd+dyoR-kg'
    '-nJvE+ymDI7+*^Xr+Qk3vI9fD<`14>z4e>zUPIPon5CE9$_u<iv%|V!5GT=QySq*=7}|gSET`G_(Kt9WXN@N{w5*02XEFB`7QC;R'
    'jL;yy247(z_==Xmc>4;A)>pJ-$lF&~w7$Y>=qoHPzQTg{70PFsvO@a}HLj2BEAskR>6(V4=)*gTnhEz#2w#Jz=p%TFF2M5hevq(K'
    '8doZiRO>GLSXviTLyXNq9OFRb9kcXlW0sZ-dB-e$+L)!^FlOm<iCOyaF-z}qJjTJ5O5O|Bo9$EXF^T=FD3lcDROv_(5e1qY)1*@4'
    'ocSDQVQKf_N;+9RyMbA*3o5F|o!UTIZG0RkyAP8<0o9a;a1+d9=nFG;WJ+HrfMZz}B%HvWdn+_JrLR-Kxm1oapRXR`nY4*Vdkxa-'
    'ZKKdlHzNnjaxy)VMFu_#-{r<ajhP4tV!flaa-N-s*p9PODjlT8qgrjTYF)29xtto-UX<ZPJ^1>;1S0kEWNesvY=(Mll=@V;ME?9W'
    '4E^3*mt~&%0`$SK1FLYB&$gCOaNHnB*-S63S~gZAHkKha7BL&)1hYqPk(9cs>u=)pKv40k7P(z&J}&*Bb@&_EP*5^C83aZ0Ks&c!'
    '(yPFS<QmF%77$ov)pLL-Y#ARff}-30fRPtmhfg1bCevMNJ{EOfe+rA*5*E^UsL7zG4JP$KvLy><2djY8r^WHAF8reHt%i^YZ?8X;'
    '-)%iEi5TBtq+GUaiI4ArG)zrYA4~HB8SB>%kPnk-Lf>cL<Sz~z3uX)P3F1ubc(SF>ohEi#0zFmTGOTpN(b%-s#%7quCYeu^%)R$c'
    ';y!-xvb%Jh=;d?z!|@e`<rlJ5xilqmE<Y!;q98*Nm@*R#yD$$)JgovhX0q~vClSR0Wy!|=@VOjSRuyJkVtwm!_?jffIf|w1XmxRI'
    'UYB3eS(dnZO6e#~Bf;c(`1zoHd+GcRGGZ>1&Y*-Vr=EMNTSqBzqd0>K;JSVQ5&2|n9y#Cne-x{tUIidxZtzh#0=2H2_NPJ2c<BXH'
    '1YH(j@@mXvhFE;PzS4;)i^Pqjvd_jZXgO>?UED$o9nG&E53-s#Rw(e5<Ep`U#7+uKrzSAvpgAK!D+kuo4ye6icsXGw4gOOKs2xN-'
    'lMvoCIG46fjCZWL>gmdw1I@bzfIVKh3NtTj4J>$UaUM6|1SN+brzE95Ce(`5?)DShM^TGXUb$kSJyzW4ePTRf7C5malqT}Ya|N=B'
    '9hO7dCwr>sbmJ%9XXioq@4di@yuZ}z%oVA%SfA$OGd8OvfIm1h1|DmCmeyGQ+m)?veQF6@7N-X~tcmK)ZgXN`Hee%=#Bj>8e_)Q-'
    '>iUT80FI=es2(sgCmy~-I0B)JF6(^xubX7ONt)h4UX_!VhdyZ+m5&Al+T8PcfozuVOT`4=E8i8Wdao!jIlc>rh`Om>J_IHVzD#(3'
    'cXKn-S|vn4SXj;^5+Yxp8ch3yI2kVqBJgg%FbK?@#JqAbtqq?FsL06C$J4%p0ZNmpgKtHYPzhgycc*<W1QhS?t#SPa&Rc5baY3(J'
    'D_KNDP-<5Z5cMYg5tRzQj&KMHHbgW80G(MZgw)@IaOFAvm-qUdb~$(jKl^r2MLiwBF*xeq78$BSF`UB(QmZzz_Z>j)B8flJbhaNZ'
    '8w4*6X5!s^c=l51IL_CBoOQ20TI>KDI?$;{TNnEvf*cPJL9$+&K!d7Wl=yNrcUD>~vy>MyMDXUa`8M=bua$c;j!Uaxmp1@xQ%1N>'
    'yj5mD$8gZ}Ky3oq+|YlLx|H=!dmotS#(F@6ls@>&?MKB{(DYX=F1H`qgm-z1(1SWSaJ<5p?)aK-7KdZW)+ZogRc<l<BL7#!$#vS4'
    '(3>B<gzGIIAHpa;Nu`CloQF@}KWQ<(9Uz0ucHS0;x-tl-qi*m(CoI>(eiVSx8<&SY7MS@?S;C5;^=##~8eewUn_%8&;%2Ff*3g-1'
    '2!h}bl<7a|21~AF3r14{{fklQ#pdXZ@p~`#5CFP6>%;&Zkp{A%!Q7kYCv0Rj16Ra0%?ST&*}#O=GXNkM`TK7u-8AgLH<F|M=SD;?'
    'cH;ShNK-3HCDqX|TFD>O+ujcnX_4J0=MxkiHWNP_!i9=@@G0~0zRchD>=PL3ilZC@r4_)X&TKLfkFs(>6d5w#Sw=kG>Sd>wSdNW_'
    '<|4{AF(0$Lt38F$ZAFUF<#{l$zKbXj{&w$E7CH_36KHCDM@z5@ryeD>LdQ9rhk@5RjQ{oP{io|$<?VLcpL9s)N!ggdeWTC~ASga2'
    'cesMktGsY=tXeh&MakA!f~uy{RD$wkY(YVYwzr>w$j)iazTK8k$4{%$Z(6L2^n6TdseSnN6bUC6(+WoO%=+iln$W}LYiz-lS8Z{T'
    '_-2dhcI>RyzKF3G?+?l`p}><#-vD67-VF?RCl~kP`r`AQHrPD*g&)}tq`l4dzozp++s5oE?g}~sa9jIs{F2D=(pNfcPxg=eZnU9V'
    'SN{<vH`#SPs(HI|I!(Yu4o-nWsl61T0tsNoSDryKuQ>0}vxesJ^I8JHC9YfrpaRZzIRKZvaz#KE{Vl#rx6L)XXQUz@Cxd;`CK|I1'
    'hLY2j869ydHw-{B<2+bH(#N_%8yH)2w?4qbtGx7~*CPVSdO!wDy34=}j5vq;9#Bo_cIY_2f0RZ_4^t@%AHQ9035Cn<%udQ&xK0c@'
    '_xjJ-&2NWS@b3!1Ms{!>H^~~8om}f<;^XVHF?3Pwt~<kwO~H(fz#J*wJoq(|BPlVzyPe(Wku1{lF^30j0CN^yxfnc9(~`%j3W*>V'
    's|P=S2I8_e#!(|#4gUo*=GYbR3REYxw(_qF`^oV)uq!>~fy8M+bc!^cyhDS>(?>#a)O3&?8K$GXTshou6C}u5SWz0CDo&78ad-Js'
    'b~pvIAD<RP2T%1_7X-W?Uh<e~#*-$%j@OQsi+csmLVvEQB^lLh6E_xYLwb1Ij}_0$>MYasnFgDr+A7v@Npu?K1&*(=f>utbN%9~I'
    'r@>LV$@p_cbdWhO%tLaoSed`<^AG{E#d%!n>eYEV=zJIGarrA(=yl(9P9JjSVx7A`)U0Kao1kGkiiTsQ96dK-#dwjjJFV7>l3zd1'
    'uALwZJXv8qlm{93bj`z7Q1sDG)X)yp%2Mp>tIwaC#6E!NsxFDNrhPPyyuuk|km^fJyMe@f2K7`aH6K33R?NwCgvFC>$cL??${S&2'
    ';oEmXQW%<0iyWMs%|Sb8yiF%?-24p~y;csV6H0b22bE>5&*{XHtJlF*&pNl$2`OjCgR7}(&*Ln`ofCZ5Bf3q@$KUK~PvL4>k>WcI'
    '0gFyO7tsnG=UE9Dc<rYqWHR3u{`;3ie0GB6M%L$6O2WTSk9Ho<+HMo?&wbWs*OQa_Bl(6Xdl@-%PYM7~hW~E6VGsy6$CWkhK~`dm'
    '^FQ8|HcTB>pi+{xBs)m>6n$!tt^O;QZ1#mbAH7sdg)@=pX!yz{Dg%cwO6<t_VL+m#!g)w^JbmQ?U4;JJcII;f;yfstN%tIHz6ELK'
    '-NckY_oZ`@>EJEMG>iI7iF8*u6NwI9eJ_o|m2EUOI;{Z{*^XbkY#*K2o{J~XmBTgJcfg<J)Rk~`J(x(j|JuXg;##Kghx~W^=&cR('
    ';_6y(8S3<2xs20k7C$l|)_uV|B&nQie-(m!bfUS*`K6NzFzKSb;hU0d=ID%zcUKE8!Sbt@aU#~Xu`ueebRH5_`_(v>)xTQi%Y;v&'
    'bgf8{&X;v_qHImZS7y?a;Mx3)*8fys2$lqy$%XN1BetMw79g1k3i^JnXM0=q%GJ#C=O6LpQfx)YYnHEkS+7Y(h@DA(I}uUKwP!4m'
    'ZEI7iVk)-&pn=r3ds)IJLM!sLlG#2xU%zxnh2AY0mC5VzNzg)S=8}vG3ECfJ_c)|msXIF)D4|sPqw%ZhMX$vfL5ZuCFA|X})=89Y'
    'qdX^}B8`?r_R0D9mcv%!`w~>9e0>8nWVJ6qh0JEG0mZcW&;pk)Q_~EEyQL{!ZDc7D#Le^CZ!m9Ik&%<>J#7_@5eB5m+2~^7tuw!X'
    'c-dazgo#&mm($nKlL29%6FwiO)Dpr`CO+2UwB7iYf|xa5TY>{$ZAXaV^BJ_m!frlPrv}e7;)4}KtGF-pUxIMuIsSEe3+n8<NZdzF'
    '$Q3ym+48D(kr;GXplAo)D;|)oJ5P+j^vqkFJ!>?kW1RY?g^<;b(v1fz5!>M=f!Ew~#h6B|diN9qHPiS5&tTL9A+UrwpTb38-2O=J'
    'zA_*4J{c>nPOM1WOhUVC3?1Y_^9j7;4-wt(+>G+J%9Esez{{B!;XY~j+k=gIEpGPoh%fWEy%`r+1gE!zTKyp>X)wFr2b;d~j$Cs1'
    'd~dJ8mV^4P+$dZ>isa+=%`{!Q$GP~J^^^8c*mWR?&U|jiS!HE0$qPKg(*g((9z2q_&Oe=xa(ehc`3`Q7)KopN0iw!xeFlrFYH{Yb'
    'FU{sc57M)-nul#5u$NtsvF+0E43(X^3q$B-k3WN^>m6XQN^2AO>Dn<8G_F<;LGhIKZsW`&SxxtY7rT+S@&YGFu4F**5_@`+Fv>6R'
    'v5CrdQdmi3(7cADn7A8`O|il6-kJL&&1d`JGL4HL9O(I(d@*|QQfXAq*TJ}KdTPH%BpkD1VJ48lz??v!gOz$AsNxo4@MDwUxz3o;'
    '3PCx2CaV%8p09JV<us|Lh|0M*#YZPir-+HDdGj4`A_<_*{Zb2n%_co);Ei|bnSjr8qaL&<+U(TZ)j@9+t15L9k#Jl?uO>j|1n9x@'
    'UQdS?N5zu5HDM_kc9R+ClBk=)FeC`hqXu-DD8~wS?>}l$mFc8~PnT*@4EyfG6^POrc0;mU+umyJ*G4kUSgbZa4vXD~@mcg?SUiNA'
    'U>-wX`nCg7`Z_ifOLgA336sE{dn+_1rLUtisj(k3M<&!X&P8%I@!~-X2*SknyciwvfI{|NM1k<_yq?)!?BQgL!H(^83Apkp=SkWF'
    'WPDrz3}Ndt0(T#8^mu-};bZk=ohi&+12i(8_Oifru?gHHe>D+wEGq(6*11y2s>(*8b{d}d2a_QTK-7r<1w0*(fdWo-xo#71yvFGm'
    'td!&OCa896!6>WH3LQHxm#%YKFyK&Dj1|BXO9n`wCP1LL&edRGQ_s!Z&eCzA9=Sa2g$!K0d3vus_#N!_?B=)QvBGg_Rn)eP0Nbvg'
    'J)@G@v@tBY_|J`05!-oMlCV1|juc*R08CF0*d~xF6Z%iGCuS?2_C8S6jBepTr3uax`0}OUmD8mhe8T)vJ17GFj^Ox?)DcLk2kRY4'
    '`k^z=m+$N}a)Q^u(*lsO9oVrb2r?^nIlu$Rc5gk3DynwZcP5Fbg=Q6Ss@A_|8(j`FaPlCeo9Vhy<Lo|2x5RbB$i{a-F>CHRI?&_n'
    'I7m-rb;M}aYv8G#(rGwzZxesnUA?78t(=FC>o{r)h4%o!$Jd9T@Kn1I0G^!J4nc{wUqEz%dALe%2#Aw2&tr)o7OMweoJ*@Gn5wLd'
    '%*7cBKvO#AA?IEP3vlsu6u1=%zsNq9uE`{!8)ln@`u!eXJ&#dE5VH{hTT>(3<G(<zvEJX^+|2goe)oBU@U5Z66+X@?cUc1UAq<Te'
    'dVJmOZYBGNmps}s<&!{^M|ELF`^Si@U}A#)5p(Guy-T)YNStN5P@iiqq9~5bG1)6d13ht6AF`~JM#Gtxs+=r`2Ce30v_}Re05cgD'
    'Kuvgc85NM@=QAWg#Xn|=pT}?j5xn+jfEYZtp#Y)?v_}HOB51ym)(a#I-<L5<BP*n{bM~#eSN>xyRO2&ZsrlT-S(wI0cbG*j0;Xdu'
    '%-&Ex#JZ1!h;LR8Vm|kRrAiV<DfI<W&d6+hb<%!<<yte`(azGA)nDge6g>IjltGeyHb3g$V<-j23+-s#p=Pz+j38LA(1VMj{W85b'
    'UkW|SX-YoUJ*ziZINy*0N-tMmmsi`rn*yo7;(aomz$s2lk1VD~Hth{+kX?T}f0y7cfi~6aZ@fBW);RnK3xgwH#|;Wr?W-}svbj|h'
    '24v&AL~)?<ye$+4ahp3r^OCC<b}MK%T-7b-VP<n_&q7jiW^R*dk4{p8hql?zTVvVIWJ7VTG~LR}@kp6-HtA3zXl2^NhfSQ!WUZBV'
    'tCo^!3E&_DACq2gEYR?lf*{uXW0VzQ$5|<@?`mp^RqMi&v2rH}1$z`nSr5L}O`=lonWi3_p&py1uDIB3_Vb4lY}qNjAmyC?po3SY'
    'YiEfY?jv{?KKvov<g~12#yW2=jEx3ihhhh^`*pm(_S&f3{Tt$`(7zpo{k^?|=?Gc<mXR}$?Ig74;>mLb3CEKniC~U<R4^aII3Y#3'
    'EszQ%wpM1{j8G+y$|J%!=}};e?fn&R&XeQ$&Vx_K^i1JIfQKU*z@+B0qD&&3qf0WJR0i~<L@Jcnnu&Lb<XM&)H%Vfk>`#zU#-veZ'
    'Odn+qFR?pzoQSpUxb9}P@tq{AA3n&_GKp{whZH#JJWjbds^Dm>gs3x3T~4M6m*KkCadXjEy@>d-UGKsGu3YUR0?uWf3zBc+RW2&l'
    'JlD4%(YIOMlI8yz<O^)GZ?{VPhv_u=A7tTVy~{18FyBOsIa_de=yfKX2zq8%?KpcdDJHe%2ZdrYuikeyvRDX!?_PUQ8MNMIFKeOk'
    'lz1tXrWp9$YjM<83geE>ma|zWy@HtnHk%E@fN&e{8YThFHX?_@-YOu!|E!1d{xct&E9*>QY8#+&!(ibpu^tO9eH{hJ!4=nWk{^7x'
    'rZ8yudJ`};Qah0btk~W=56DUx#DBZiWA*Ktk2R8Yrm#kh&|qAO^)9WaT8--O%j!-mep(f4Ez=<kF}_9$OuN)ZssStLi1p-IJw=QP'
    'sy)-e2#5&d8G+8k+D`*~`}wOT!k@n~GUu|^B=)=s9me(v3|EbTYJ$tCiRuib7(NI4Cpgm1Hn^OC0pe`2Is@!rvhFk)-Z3&*cQp2@'
    '2^z-n=N(`K(d#P@h%`XvhGGG~SucKa?fJ&>r6R4K-WAgcMOpZW1`{AejD6r8jSJLgWz+$Js?X2@QXkeX@6MRV6TWbhU*3y2(IZ);'
    '=i>nn+Cbq6J0Qb4Hk=+<l>c^9583k2FdW6xbCiAM-JM;4;@pG%_3G~Gc4pt+++TgTy1&x*1c(fWQzV^4F^qHJ`c9PI9NWPxBGMdP'
    's^)&OwUESfd`+0U<QL8ya&!B?yI~MW1piT7h(ABKk-exg*h<j;p10m$hyv?rX|Kc3w~(0~7DJ8B8cs0K$wodQW7`)&j;ue%KsJ|S'
    'rf`#>GAqg;ht@;sq6=R}Um`$-R+K@nX?+xEQMj_R40$qCcqe61LmUo!7!ZBuCEZa28z!IfD-}cEY4Om-;FC#b;KhoWBvg1K6pQDF'
    '&fLa$xW0<tNm<ko`%@GRTshAakzJ`6`pC}0KqtH6YLf_5Zbcd7&@7a2I1=%rv&My1ltB-zj|9z27YDGZ?Fymyu2T$bv6IeY&_s8q'
    'Wl=*MOa>?rz2z$OaJ@rO2Kju+6i4&IMIv1uF0_3a<lXfWW!RrM!6PcMZ2|PSR8ApXJ`<l-Yw6`Rk4hZo;Ipz*Y6r#IPDgOemLmZ1'
    'HC>SC2$Juj1S(VYvcz}sL(H!qJ!_U7#MR__oQqHIK4}j{4+nyX_5j_{P79rtTVRf7_8<0!eG8v!YSR`%RyRslvR5LuK_~4GO=ndx'
    'Ch-m?G<bP#qCzqT>Md13R5|Z00_NI&r;$t-i)$&C@)2L@l*83JjJ*_DDV3Hiiu8Q^TB)V@9t|BVv#1sfZ()gZR{54*<=`EiwHG`I'
    '`461f;=^bA`s(xNJ?g5$$cYaxdq%aJ?@$9*(Fe*c16kQ$udiyMr)l(&%hb&5blyfHD~$sbZ7gzZFLVYYKv1hxwy(Z=9+5Cd4~WB9'
    '$N%9l=Ii;8w0WpJ&xc5wxyM6NYz=>xzg7M<3e)#;QY89ZkFzrKawjb#b9vxQ!4DRec&bkiVz8`K*3o1_2^KGcxVirI_G`;1f&%oo'
    'Kc)oDF_56ZtPxc}V#bXnDs;M0JVBz@%I#_3z?p{>6vS)d3t4dF_}Bg>PDJDd%TiqD=6|kArYDr+Y>dK>iiQ(}9>lm)pSG5&3cF>v'
    'YB8`Vg@Sgx{owvUc3*ifAT@Tr%UM`zuU^lh=FfTI3t9plR=)C@+^inNe10sHl@oZ2(4SW%Ya*0=E_Rmxu-RmWpNKW5T_C`?Pb~jv'
    'G-bn`z1@dadM&e01pgHneJK1LY<_xm`TefTD&J*4O{*uDqg;#(|7qI^3_m?^&bPS$%iwgYsx=%Ac!`7C+#0q7)Elr32!Qb<5VkDT'
    '8@Ch3m2F<0d3a6)u~<F$qAH!1AWpLJaRpT^$M*%~ywS!1_jflpvqpv=ns}k>NhCzRRe7v@o|T+F-_Zb;`m2Wn<N^S{ZnCWQs@o<h'
    ')P177r-Pn0<M9`?INA@uwl%4KSL#G64Ih>|&c)8*(mqN@%bK6Fg?~7$p|2$(&)(6}J`YF>f4lG}haBO9qs89~WUGB&j-47=n&X0?'
    'd8Y}uKs6t^VA_sJf5b+8UqRFY{17AipoPGRns=a9?{cUl9?YF+K9dTgo+B$K)C7Kzg;R)FZZeqRrXq<FhQ!-4>^Li=Z5YxL?Wr!8'
    'p=DEy77IO&P0^3d(pOp$vHq<26h)Tw!jEhRa;I3hPP~=(*PdK)$K<x4N?uv5yIEXm;JrXHDqig94HY*N-Os+<RIg5FzvvK56S6U;'
    '+xDOjv7xxJ9l-&DR1VspKr#+z0Z_J%VDFtsO8O>SyH>fOayl*QhdKE4|D*Qe8v-K0ycW|TF*jUDrvlD)@f?@Ea^d{`QFcK+mT5{p'
    'Rw1i5g*9jhNRGsX>%^dE6#hB8`K_2VFA6~7a&Q@DlC>#2d(($w#5Y6&)GBq1)R0(gidalZY@`@|A8ajp?}zSpJ$Of%r1?r)*T`(y'
    'S#|1I24a)$<bFs?v1N%r<S6;z(bRpZRS1t;)_J(N`&=<%yc|vN(PDXqci}^NsPMFehAyK6XXU&cAU}gA?+Mg!JR0L`VT?*KW<XJO'
    'MGp)`z784|ub!_4LCV*IBO%pv=CianHAR|bl6~C^yhO8~yI~L~(Z)@(6)?TdzW=-$Tiyitjy_bqN&<t>b=HpSB`?rVS?!-VEPvk+'
    '$NmtT<9G2A!@Ha9R}E1cp=;lh<8K54xBYhwksB*bpAa|CYv1t#-ASy&9DF8VO6{PSi0KH9aZCeGvL>MEMv`$TgFsRp$7}*u8j<<z'
    '+XqdMMFvJ)`JfdfJ-G`tyuHct>-No;`@8?qWP>ssyz<SHDa3If3nF7<2(F7Ywy+CE&P&vAAlolh{}5vCiR!(U>3LBn+CH~+l2S_)'
    'N16B-)YEq38&zV~d@TqLe6<xJh7Y}`-pvk^NzB!z=KL0WVA#dtbq*~*p2JA%F+*SZ?WE<tOkgo=t5B*}emnemN&M&S)z|7>U)e7@'
    'w9|xaZ1}c4=yn^58>4%&0MKn@n&Lu4)!|?$er)|2pdu=L7!*jhvjdPIRg(hWuJrb)%XDn4U0P=XW7h-?+YSlGO4%QquwvWi09h%!'
    'oD+FY;EMZ48UH*=o25tYI2WJpc+wt<&Itq&_0G0z^Mx<-x4pIv8tv(R+y13$g9a33Uc1NfsVaAnLqTP`LmZ#4a+mnGFwwYw=OmSu'
    '5RNkOvB9Tp#y7!)ocY}G0!+H`6)%+3`9`%k>aGrP3BjAYhJ--9mDi_{Qs%oL1}uiwi(+{_YVIF7PNXjkeyd@p4JPuV1dO>kQDfJn'
    'kr8L^KuMP!$)Iz(7_9?m<tZLAn5H8UW7nb45#}C+7{3OMOcdrXKtor030g5V{rjVrh+jk$2ww}}L3$a%IrBMA;I{j41+c>!cZ0Po'
    ')^L@(IJz-fZG0R?yARVb>f<na2sgnz#yaCu`Z^UW%R=gNfj#$DXsk+KCu60W+Fh<UwiCIJ_G9=%3)W$Vi_G`wa9V7F-LtTI=f<+{'
    'RuC%Hw;Q4d$Neswm|v-;T3(bO!zd9^e31sGOX*=RKIMO!f6f1`MXvrcW{)&#G_w=%{rCTE|NRub)#E^Z?#0`A40u;k`nCb^;X04b'
    '2jd9`)C(_xXPkf3BwSUzO$yic7ASo4@0vtBWML}2AbYtJo^kPEgOK~95eLX}Ae(sGhyfV$;ipY%^Ju^VbQCT;AHnMtA2zAYs&OYB'
    '<Y<GS$N5M31akd86V&$nC2&>}3I_6nkDJu%iNysrMzpd2u2Iu5<bXJKo)C=l_Nyk{-*m(UuPsN?Nfi1xm=C^g6gP|5`RR`}iow`_'
    '*QiY%b3y#$5hbKM{Ip5XQx=hPM#A<(i3Xf>>DxwUH56vU_X5XXUPR*0jTZ^qo6B~jr--!xpUVtBr~EE2$qqIv5qWO5wIa<@`m5vH'
    '#du}=)AkSclf;}BQ$IO<7D%^=>TP}Y^ZBZqxw6yFb}W36vAOs;^5!#<&X`|+(~^to0~gsraS_{S_r;aJUx8TJzD}5rznrT7bT~AH'
    'dM;cqTWCH|bF4$XRb`oH-=CUdk8`-@2zuRyGFsY`$;cG#=DW+<0oT}EMy=t-tPA)iv?JDvU1-FN2V-N5DXd7$%ZjK@>EY6*xcs7K'
    's~NRsHwpv8&H9&*x<@0=XU}|NV8?6UOR&A;K`~mi_f3RmJ(^mkQ1dzCOUZjUZOD7}xLGWGF-!HOJ@&(|Fjw?agTZY}Z+OW=0L;}N'
    'RSJ!IL3@M4+^jRO=n!oADl!8T{#iIr;@3cAed^auI|Fk35xy#Y(p+fx({Y~ze7-u5E`e6+-xdC=P<j-7znqw(&0ouTDEQZ`v&EgT'
    '7vEs6=m(7j56&-pmU;BdwH}dw3(fBa{uO9Dicud7%y8ze+QyaoYg%QIh$x-lYz4gZh5V)xFA*!yS3{3=yIhI}?Q%2W=gRw+CXsvT'
    'W#hQK_eC&(Z4FGq_C<iqdRGDm)Z-SYXU=NvYhF85_Yub0y=x{s^$`Q=Jk=bJ`M8M%kHlOoyg<y`&ygQ}gKt!L+*ok*)`S6izJVe('
    '|3=~BofFK%mG_tEw%ULC8HU>tE81#yQz9OGmYd`#_&3@rhsU4g_97DgO*R?biM2?d!E3*USNZ~9ms@Tq{G?-lVir1IXNyjL(471%'
    'iDZKp9)t{zzQw-_95<dvXTTN-{|-VRmj+#>^Nyw0v0IGMMlpEee084B&ak4_b=;X+^&!T3U)5}*+sN<*!MHn+NTXf1fDpv1=?tv;'
    '0WA5~p#7{Azq>!K{M2jc2ArZI5_!Ca&cP>Uy7yLMCeo(17sk;y`1Xq9#zK>yOnT<Y^VNTB{Pl_-UtBwz*zrH#>f<i*T-ezY2#pqg'
    '?W{6&h~2CN+h5s>F#6#{^Mi%peUaw~A2g~v(fHr?b;+Oj?BgQMA9KhaI|WqPf@k*qJ<W1yMu7Gv+CXPnJzG%CGGbk^y@Q)k%!+uY'
    'ck6a#>%al`YS+tU6;hr##U^z3xl%(A28rVZG3YK3cVB|-xUT%fp&2+VP(in78U)(dS%^dgaTw*dBn?NkaDNtoNaLI^knxVtyoBmZ'
    '-U}~SgeZ0)`*3j`aaPKCswZuNw+qt=E!n*Lrq_g^@Qnj!9Y2PJZ77vzlJwxxswMr8kJn+a@Rm&o@A6<7hdkhMvocznhke69u;%T}'
    ')+2`4Offc2tC8w#qDCZIuchg}Ki?OAn*i)MFWcDmq>)BqTu{{VU!j{?L%gteSHzz6Nts58_Xf1YA7tadgTHljz&kHsPrFo}Nz(N<'
    'C<2pS=KdQ;tM?x-W+3*Z8P#WNWQMYxi01?qbzZ_T?_Ie@p%00T2+yes3Tr(f2fbN|oeIKU2wK7|OF86yQm9etV`A!YBGxFNkHfxg'
    'L1qoMMGbd5m_-<A@8<%xbhjlL<vTFK7tbB0AFd|N!WE9{<BwS}llL*b{JR0|qpVmH90zla`vRKJa2&T2V-{3nw&OnhE&}hbCMOOL'
    'GF@x}&y|1M-^i{*c@sz<7Wz+OZfD1NY$qumW7IhWbXw?n%tia4o~7S@SPoJhKWsEhw9R7Rjn<<&L+F~lYfTmd)asd(mA81=Wy&i5'
    '(u7@Ae)xw8>`%8}f4#fkt>8;CkB&7Q*^lB`{$pE*><NPWhj-fOE87n(2dk%8Q`)_@uzOWO2mVnW1DbnW>u&Eh9JeRc-Tp|MnZ1%_'
    'Zz3^o18<+%JjJ3N;5aSS8v#e@<2D#$^Y~(TYy;KRI?`Qc2j(x{hhZY4IcI$*2Z6rcqVT!QW?!~G+oVop_g~F!pwj?)D`Pcr?L>aq'
    'hUjr_w4DqKi6WnNu@7?D+k~0kHpG6?@Qxat*JLhaKo_NPT~W*315p~%_$s2+Cdno>?nRum5lQ7IUXfg?5f~Is+P2a=O*-N@&Sb!3'
    'pVYe>!w1Ke<A{0g;U+^pUQHscihPEt;YD1kXFQYr(DFWV((5wbuf?~}bsjcSdG$sN>Q7t*b|P`u4^f&7>z<0LLMnLIw6+ua;@jz#'
    ')4pluX@VFL_u===lD;%aTB@DYI^lfBLVa9-QPu+$>$GeySYBMG{>}-K&v$x&PxD<ocu6`<1vrTqt`jf4m17qz6if2^qN>PNw5gkY'
    '-hFZZmSL|q>d`=Tcl(jhneIz6g>*coLAr>-l}*RBT%0Mm6C!=}BO(*9E65bkVP6C2b^~k}HRHL@b}^TJC)^}iXq~OQ!jWC>3bE&r'
    '^P_lF^Rz@2;-ZDngomRk1>x_G)Gt|X5JoG<$LD)eo*}xb8C`g~o4^Bp<gNy9QJ^8dy&(nP;9w~ma`ATc;8f1gl*==Nb}%F{3{(ce'
    'upt;sNobN80Mi|RFd^yq&(4#V21P_ldR&|#qpCHOg<?ylvM1%43JEL?y1zToYO}r$V=oX*#|h=U{3Z;J+Gb|b01z<SkuEmq2{C9^'
    'qh4&dS|i`Q5}#!ioTwe#U0$wcV&68CW&#8-vpGg=yjt^&fOwf(VLZ?iVm)SPh4J93tnhA=`umqee0GB6##xHnbSGrK)T9>}*L`Gr'
    'BT)E5{{Q&VgFJ4sn|fGpt6)F89Gnw8Ew@4rwFo*1WM8qpxKo*^-m;mAKR2?4p5tr5FOsL$`Kbpv@%!)ci-B;H|2Q<uc@Y&L4=P?D'
    'd*{sOV*ZnLX^sB1*ZWt?`sx2E(*5K+FCzLWugrh@e}8%iH$j?u;XNmtNc?1PxA{72&kn>!lDwGR{Pv$WU+zC$eYQVe{g0bF`{Sp7'
    '-v8&_&Fo#%p7LzRSw&ot?P&4y%_tUzU{=nvy$(YkSvaL)-l%{EC_Tq{T2ct8RLmO{(C89HKyzoE@uiYfWqEH@WU9y1+l%ZWasu}e'
    'RZ9CJ-l$+y6U3du1Q#^=tqc>~b8+um5X^LhA(%+S-hAWu`L!ab0y-(`Z3?P?Il&OrE~rNp(Lo_^R5+@~Oxg=)nZCq=Dw$mgZ&NHI'
    'oWW`A`5RQJYzug!ePxIe3M>V(P__lUQK5`bgc65~WbJQa+}=_Y@<xR-#);8ZakjSsH##c{d85L?8QDZ(lAnk`6wR)PH!7GZieOe7'
    'Kk?Q+u4oPld7Hu+T%tr~ffGgH4^+|Yi+H1g>7fWltRBRC?gdL!*&LSgM#W>H%mO$`lKwx?dkQONq7O=Wqv9E$EE)K5f*Yl63wWbK'
    '8RHB%BjoXB^md1vgDJ{<Srp(Ju>AXPQzXMnltJc$lemxB2oQOh^QfRVDkPlftYBwR3CViHLK>jNXxoS4B;we0aP8blQEyaGBa|&t'
    'aXcpwQBlYn70v|3)TI~7iN8XRKtv}+z0pOs9?G5@e`P-k2iF}HWxP?*3~)pfF70&DW#v5Mil<agTM_lois)}Yr4{-q2>#U%(@OuV'
    '#X)GjsfDvuYPI%!@%OZ;|DWGO-ZOPv7Lf4d_i~}dh17m>f_XO?{yLk%ig4T?p^GqHg<<k&Q%dr%$o~>3v_KzZfj_*IZ@7egcDzQc'
    'rv?9)aG`}8_&%LL1K<BIAtDIzyKm3ECptOq%lj`;LW|N(Tsk@Ch5i3fi2v*V0@<23DF'
)
TARGETS = json.loads(zlib.decompress(base64.b85decode(_PAYLOAD)))
del _PAYLOAD
# nn-unet-2 (2026-11-28): the segmentation losses and UNet, rows of the payload's form (the payload is regenerated
# with them folded in when the endpoint audit next writes it)
TARGETS += [
    {'endpoint': 'mojolearn.Sequential.compile:loss=dice', 'public': 'mojolearn.Sequential', 'op': 'compile:loss=dice',
     'reason': 'Sequential loss added 2026-11-28 (lane nn-unet-2)'},
    {'endpoint': 'mojolearn.Sequential.compile:loss=dice_ce', 'public': 'mojolearn.Sequential',
     'op': 'compile:loss=dice_ce', 'reason': 'Sequential loss added 2026-11-28 (lane nn-unet-2)'},
    {'endpoint': 'mojolearn.UNet.call', 'public': 'mojolearn.UNet', 'op': 'call',
     'reason': 'segmentation model added 2026-11-28 (lane nn-unet-2)'},
]
# nn-layers-3d (2026-11-29): the 3-D Sequential layer methods and the four layer objects, rows of the payload's form
# (the payload is regenerated with them folded in when the endpoint audit next writes it)
TARGETS += [
    {'endpoint': 'mojolearn.Sequential.' + _m, 'public': 'mojolearn.Sequential', 'op': _m,
     'reason': 'Sequential layer added 2026-11-29 (lane nn-layers-3d)'}
    for _m in ('conv_transpose3d', 'upsample3d', 'batch_norm3d', 'instance_norm3d')
] + [
    {'endpoint': 'mojolearn.' + _c + '.__init__', 'public': 'mojolearn.' + _c, 'op': '__init__',
     'reason': 'Sequential layer object added 2026-11-29 (lane nn-layers-3d)'}
    for _c in ('Conv3d', 'ConvTranspose2d', 'ConvTranspose3d', 'Upsample')
]
# fft-3 (2026-11-29): FourCastNet's AFNO2D, the Sequential method and the layer object, rows of the payload's form
TARGETS += [
    {'endpoint': 'mojolearn.Sequential.afno2d', 'public': 'mojolearn.Sequential', 'op': 'afno2d',
     'reason': 'Sequential layer added 2026-11-29 (lane fft-3)'},
    {'endpoint': 'mojolearn.AFNO2D.__init__', 'public': 'mojolearn.AFNO2D', 'op': '__init__',
     'reason': 'Sequential layer object added 2026-11-29 (lane fft-3)'},
]
# frame-output-1 (2026-11-28): set_output on the transformers that define get_feature_names_out, rows of the
# payload's form (the payload is regenerated with them folded in when the endpoint audit next writes it)
TARGETS += [
    {'endpoint': 'mojolearn.' + _name + '.set_output', 'public': 'mojolearn.' + _name, 'op': 'set_output',
     'reason': 'table output added 2026-11-28 (lane frame-output-1)'}
    for _name in ('AdditiveChi2Sampler', 'KNNImputer', 'KernelPCA', 'PolynomialCountSketch', 'SkewedChi2Sampler')
]
# set-output-names-1 (2026-11-28): get_feature_names_out on every transformer of X (bindings/feature_names_pack.mojo),
# and so set_output, rows of the payload's form (the payload is regenerated with them folded in when the endpoint
# audit next writes it)
_NAMED_TRANSFORMERS = (
    'ArcsinhTransformer', 'BisectingKMeans', 'Binarizer', 'CCA', 'ClippedStandardScaler', 'DictionaryLearning', 'FactorAnalysis', 'FastICA',
    'GaussianRandomProjection', 'HighlyVariableGenes', 'IncrementalPCA', 'IsotonicRegression', 'Isomap',
    'IterativeImputer', 'KBinsDiscretizer', 'KMeans', 'LatentDirichletAllocation', 'LinearDiscriminantAnalysis',
    'LocallyLinearEmbedding', 'Log1pTransformer', 'MaxAbsScaler', 'MiniBatchDictionaryLearning', 'MiniBatchKMeans',
    'MiniBatchSparsePCA', 'MinMaxScaler', 'NMF', 'Normalizer', 'Nystroem', 'OneHotEncoder', 'OrdinalEncoder', 'PCA',
    'PLSCanonical', 'PLSRegression', 'PolynomialFeatures', 'PowerTransformer', 'QuantileTransformer', 'RBFSampler',
    'RFE', 'RandomTreesEmbedding', 'RegressOut', 'RobustScaler', 'SelectKBest', 'SimpleImputer', 'SparseCoder',
    'SparsePCA', 'SparseRandomProjection', 'SplineTransformer', 'StackingClassifier', 'StackingRegressor',
    'StandardScaler', 'TargetEncoder', 'TotalCountNormalizer', 'TruncatedSVD', 'UMAP', 'VarianceThreshold',
    'VotingClassifier', 'VotingRegressor')
TARGETS += [
    {'endpoint': 'mojolearn.' + _name + '.' + _op, 'public': 'mojolearn.' + _name, 'op': _op,
     'reason': 'output names added 2026-11-28 (lane set-output-names-1)'}
    for _name in _NAMED_TRANSFORMERS for _op in ('get_feature_names_out', 'set_output')
]
# sc-dpt-1 (2026-11-28): the diffusion pseudotime, rows of the payload's form (the payload is regenerated with them
# folded in when the endpoint audit next writes it)
TARGETS += [
    {'endpoint': 'mojolearn.DiffusionMap.pseudotime', 'public': 'mojolearn.DiffusionMap', 'op': 'pseudotime',
     'reason': 'diffusion pseudotime added 2026-11-28 (lane sc-dpt-1)'},
    {'endpoint': 'mojolearn.manifold.diffusion_pseudotime.call', 'public': 'mojolearn.manifold.diffusion_pseudotime',
     'op': 'call', 'reason': 'diffusion pseudotime added 2026-11-28 (lane sc-dpt-1)'},
]
# sc-scrublet-1 (2026-11-28): the doublet detector's public methods, rows of the payload's form (folded in when the
# endpoint audit next writes it)
TARGETS += [
    {'endpoint': 'mojolearn.Scrublet.' + _op, 'public': 'mojolearn.Scrublet', 'op': _op,
     'reason': 'doublet detector added 2026-11-28 (lane sc-scrublet-1)'}
    for _op in ('fit', 'fit_predict')
]
# sc-cyto-1 (2026-11-29): the cytometry arcsinh's public methods, rows of the payload's form (folded in when the
# endpoint audit next writes it); its get_feature_names_out and set_output are in _NAMED_TRANSFORMERS above
TARGETS += [
    {'endpoint': 'mojolearn.ArcsinhTransformer.' + _op, 'public': 'mojolearn.ArcsinhTransformer', 'op': _op,
     'reason': 'cytometry arcsinh added 2026-11-29 (lane sc-cyto-1)'}
    for _op in ('fit', 'transform', 'fit_transform', 'inverse_transform')
]

# gbdt-import-1 (2026-11-29): the imported tree model's public methods, rows of the payload's form (folded in when the
# endpoint audit next writes it)
TARGETS += [
    {'endpoint': 'mojolearn.ImportedTreeModel.' + _op, 'public': 'mojolearn.ImportedTreeModel', 'op': _op,
     'reason': 'imported XGBoost / LightGBM models added 2026-11-29 (lane gbdt-import-1)'}
    for _op in ('predict', 'close')
]
# nlme-1 (2026-11-29): the population nonlinear mixed-effects estimator's public methods, rows of the payload's form
# (folded in when the endpoint audit next writes it)
TARGETS += [
    {'endpoint': 'mojolearn.NonlinearMixedEffects.' + _op, 'public': 'mojolearn.NonlinearMixedEffects', 'op': _op,
     'reason': 'nonlinear mixed-effects estimator added 2026-11-29 (lane nlme-1)'}
    for _op in ('fit', 'predict', 'simulate')
]
# scorecard-1 (2026-11-29): the scorecard and inference functions, rows of the payload's form (folded in when the
# endpoint audit next writes it)
TARGETS += [
    {'endpoint': 'mojolearn.' + _name + '.call', 'public': 'mojolearn.' + _name, 'op': 'call',
     'reason': 'scorecard and inference functions added 2026-11-29 (lane scorecard-1)'}
    for _name in ('woe_binning', 'woe_transform', 'select_features_by_iv', 'scorecard_points', 'scorecard_score',
                  'population_stability_index', 'characteristic_stability_index', 'ks_2samp', 'scorecard_ks',
                  'logistic_inference')
]
# sc-cyto-2 (2026-11-29): PhenoGraph's public methods, rows of the payload's form (folded in when the endpoint audit
# next writes it)
TARGETS += [
    {'endpoint': 'mojolearn.PhenoGraph.' + _op, 'public': 'mojolearn.PhenoGraph', 'op': _op,
     'reason': 'PhenoGraph added 2026-11-29 (lane sc-cyto-2)'}
    for _op in ('fit', 'fit_predict')
]

# shap-interact-1 (2026-11-29): TreeExplainer's interaction values (one more public method of an existing class)
TARGETS += [
    {'endpoint': 'mojolearn.TreeExplainer.shap_interaction_values', 'public': 'mojolearn.TreeExplainer',
     'op': 'shap_interaction_values',
     'reason': 'SHAP interaction values added 2026-11-29 (lane shap-interact-1)'},
]
# flowsom-1 (2026-11-29): SelfOrganizingMap's and FlowSOM's public methods, rows of the payload's form (folded in
# when the endpoint audit next writes it)
TARGETS += [
    {'endpoint': 'mojolearn.' + _cls + '.' + _op, 'public': 'mojolearn.' + _cls, 'op': _op,
     'reason': _cls + ' added 2026-11-29 (lane flowsom-1)'}
    for _cls in ('SelfOrganizingMap', 'FlowSOM') for _op in ('fit', 'predict', 'fit_predict')
]
# audit-verify (2026-11-29): the wave's public names that had no TARGETS rows, rows of the payload's form (folded in
# when the endpoint audit next writes it). Survival (lanes survival-1/2/3), the GP fingerprint kernels as their
# siblings RBF / Matern (chem-graph-4), Sequential.flip (nn-3d-infer), the radius estimators as their siblings
# KNeighbors* (radius-est-1), the image functions (image-resample) and the pharmacometrics functions (nlme-sim-1,
# pk-ode-1). Their fixtures: _verify_api_utilities (WAVE, the kernel branch), _verify_api_neural (flip),
# _verify_api_estimators (the radius estimators).
TARGETS += [
    {'endpoint': 'mojolearn.' + _cls + '.fit', 'public': 'mojolearn.' + _cls, 'op': 'fit',
     'reason': _cls + ' added 2026-11-29 (lanes survival-1, survival-2)'}
    for _cls in ('KaplanMeierFitter', 'CoxPHFitter')
] + [
    {'endpoint': 'mojolearn.' + _name + '.call', 'public': 'mojolearn.' + _name, 'op': 'call',
     'reason': 'survival function added 2026-11-29 (lanes survival-1, survival-2)'}
    for _name in ('logrank_test', 'multivariate_logrank_test', 'concordance_index', 'concordance_index_censored',
                  'concordance_index_ipcw', 'cumulative_dynamic_auc', 'brier_score', 'integrated_brier_score')
] + [
    {'endpoint': 'mojolearn.' + _cls + '.' + _op, 'public': 'mojolearn.' + _cls, 'op': _op,
     'reason': 'fingerprint kernel added 2026-11-29 (lane chem-graph-4)'}
    for _cls in ('TanimotoKernel', 'MinMaxKernel') for _op in ('__add__', '__mul__', 'bounds:get', 'n_dims:get')
] + [
    {'endpoint': 'mojolearn.Sequential.flip', 'public': 'mojolearn.Sequential', 'op': 'flip',
     'reason': 'Sequential layer added 2026-11-29 (lane nn-3d-infer)'},
] + [
    {'endpoint': 'mojolearn.' + _cls + '.' + _op, 'public': 'mojolearn.' + _cls, 'op': _op,
     'reason': _cls + ' added 2026-11-29 (lane radius-est-1)'}
    for _cls, _ops in (('RadiusNeighborsClassifier', ('fit', 'predict_proba', 'score', 'classes_:get')),
                       ('RadiusNeighborsRegressor', ('fit', 'score'))) for _op in _ops
] + [
    {'endpoint': 'mojolearn.image.' + _name + '.call', 'public': 'mojolearn.image.' + _name, 'op': 'call',
     'reason': 'image resampling function added 2026-11-29 (lane image-resample)'}
    for _name in ('resize', 'rescale', 'zoom', 'map_coordinates', 'spline_filter', 'spline_filter1d',
                  'resample_to_spacing')
] + [
    {'endpoint': 'mojolearn.pharmacometrics.' + _name + '.call', 'public': 'mojolearn.pharmacometrics.' + _name,
     'op': 'call', 'reason': 'pharmacometrics function added 2026-11-29 (lanes nlme-sim-1, pk-ode-1)'}
    for _name in ('vpc', 'npde', 'expm', 'expm_multiply')
]
# cov-neural (2026-12-01): Sequential's fitted-state members and next_tokens, which the endpoint census lists and no
# row routed (tools/verification_endpoints.py refused them as unimplemented fixtures). Their fixtures:
# _verify_api_neural.py SEQUENTIAL_STATE_FIXTURES (params_, the optimizer buffers, the digests, the pickled copy) and
# the language-model branch (next_tokens). Rows of the payload's form.
TARGETS += [
    {'endpoint': 'mojolearn.Sequential.' + _op, 'public': 'mojolearn.Sequential', 'op': _op,
     'reason': 'Sequential member without a fixture row, added 2026-12-01 (lane cov-neural)'}
    for _op in ('__getstate__', 'digest_', 'next_tokens', 'optimizer_m_', 'optimizer_v_', 'optimizer_w_', 'params_',
                'training_digest_')
]
