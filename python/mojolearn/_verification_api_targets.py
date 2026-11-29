"""Endpoint obligations from the 2026-10-27 gap audit, plus the Sequential layer methods added 2026-11-22
and the Sequential losses added 2026-11-23 (rows whose `reason` says so); not execution evidence.
The three Mamba3Block owned-weights methods were dropped on 2026-11-25 (deleted by lane/owned-weights-deletion)."""
import base64, json, zlib
_PAYLOAD = (
    'c-rl~ZFA$elA!xnI_lHii8CIHdOvsWY`9#mJ{4WAuC_eYXJcc7K}(R#E{ar>l*{go{qGBsl1NGv2$GqJwC{X5eaZp|;K@X0;{AXA'
    '?{|*pI+2Lp{r!KwTL*sxo^V3{;_B|homhn;irm0|_qW0?p6kp1+UsB;yrX3Q>u>Mok7E8k`Ih|u!e49x*N@-*{oIEyY<neQCyqn+'
    'VH*qEmL-X2G2h0?=l=fA58|JkNLDTq3;EM`*Iy(b6Y*n^{M&PUu`A1WV)sed!k3@g|1H?a#1$oMwhx{=KVK`EBot1R)WF|*-rwFu'
    '@&jA>(RW*a?QAw_U4A@@P{==RUSwtbe>;5Y-%>Ico0q>22AA*t&)>}Qm2I~-PUx&7II{1u585)Zvv6X^-ldp3p7(B#y;Lv}@ZoT3'
    '9C$PjWG&%X&pnybm1rv|?@L1lES@)xpM1y8SS7G~WAoY_A!@h$b}Yhb>V&$zE5B5!1b=^^qW|gkN)x9{$;b#N^(HaC%>XgBqHx4&'
    'tY<S~ktt#kC9#nONNnxcf0y#s;<X8bjR@lx&F)wDHWCsibY&UtdgCQvCQ9qHaNY+&6kn&FZRv`z<RF9}iS>ggs?urEJjuq#zE!mx'
    '-`J7!UWmDyMhnZWKaVpX2xSB8`@5T)*`d2v6-7ZlkBH(>h$sz+E~g_-QsC>fu)2ZTgOLjWdMI$D`l{HULfv~kR_cxtaV#Y(TL$un'
    'Z?}s%pvAGP#7XTExmcIuda>+=Cqa!=@?=efa>&Kb@fMp+=68u$vp4t9@U^Tx5q$He9*S<2rMGk}Jr!yGW*$luU99}lnaBE!v(y)|'
    '5O*Q5fR97p*|VG9>@QdMpT6B3a2}UdO?20gZX}=WNc_1K{#@9>CU)1U`9J`u2W{)irU%}WSlH?8u6^)dnobXrR+2!)VHG+HT?$Fs'
    '3omdMc2c0Q7w$ZUG>R2UbXr<9n6w%2N;FaX|Hkk*_CO?bHT|zKIx>|rr)}dAFtY8MM9=baNO4&`;NEH6yf+0^XWZANSS=16*LVF@'
    '_KPN%b-O{H>&t3;o@Aug5rc<6#5_JNtMNE+&5j?+z%A_r?q7!m%qF9?b;rKA=WtjK7}QLR!eEqrBeLVbUWg}mE=X9O6iEei+#>|~'
    'D91FUIClk-!6eX5yr}prPTkNL9O$q&#s`|(Fv7lmR34RXPI^QrBl|EKaGo63a~?c8u4f9Tf;=3NK_>N26=hN(9bHl)rSecGC6eJJ'
    '&``X&hqFBOCLrK(_9yr_Bhs)wG7#1eF9|w1ZOmjOT)G@kU=$ld&r>drELb9lJ7r@7dp8e*j<Hx6l{Q-HRn_(H=PCZKjq&%_Hf!`d'
    '=(G_KLw++yzmrcL0ionPKL4G3fDQzeZ$$Y!c}NL_lwVZ&J9$_Mg_2!l`8#=N351ecQ1m-_ROCEs<8q#v?vY3uLB2(zAvum4ByhOZ'
    '?2l;3jnnQ39A0&+IL&w&U+QlNscy)zNh)ylwE7wZo~6C(p`7bt>BjIoxU-K|LpZ86)Xvtq?`J2NEwy_DfhLi-a}lAP?K}Fu5s;(N'
    'ln`Wu3^FnZa?-B{dFwp40C~t|s2k_CHqwo|LgUko@jz;IV=$1$yD=h2bvItPN%7Z@t~GPy07LuC+etn~2dqxpL~_Im4y80;$+*vt'
    'mO;3N43dum<l}NkXyz*F3wQPS5QN#up8j}1LpPZ`UJ6;|P{{H8TK3Oii{ORM6=N3i^pXxT(<6Xb=Aq^gARJrP=gy$%wm*5cT)Ms+'
    'zkHQG+gUmB@$FA@ZyO~S7*(aylFVs7K0dIr?f5>>0P@6#Z9)M(omAl|^HNBN7ecumHi>^a81TZ+*UqDL0kxesAOp_+09*>~{lRMG'
    '1#1ze`L8oExc;hII%m>qNvJw6AK!461HOOYAcAaF01JQqbu#piuKZ#+e|$MC5%xy|&O(S#g%EKOg7RRLVIgpdnuug!O(uM0!8e3L'
    '^%Uwb%CJm0hg2w1X&+X3viu~szxpi8k7s{w9r*!0`qg>)gi2@HMiD9@U`3i%ZZezP9jJPD0RlA?^K5^;y1Tla*|#_MS0AqKuk>v)'
    'ic02l4GS?3)|=g2@sw6SQH-u^kSD*s=wx!~pbvUO1@tg<Ui1(rDWx5ClK(;)(0ADvt0)#rtAdzTzU$S_Nwd;TkbQVe@>dZqow@V}'
    ';9L6Yv7MHV5AhNb;zJO4WU6*33>(t8HwA^XT`omPhbb=(U7Px2NKoQWGDy3k&^5`LKmw9B!i~k6j8d^Yd{m(3-Hi#m+@UaRNTVsJ'
    'K6%0?W3(>|9}%dB^930pU(j^4u>}c8#@X9B9i&2W=-zDvs7X$^%J$UbLpl_N4QSE>bpK1wSw(~~c(FWmO@bWZEyG}KdoJjeGYU+F'
    '(y%cNMu7UXc6|~+Svlxk?NX&d+c;?O-qSucpE=h<{V8TyTf*YIWCKi3y-3rN9>T)o{VbnCRj)V#0V*8(bL1z}H^;JL&SQ9Bd|$AG'
    'RyXA<cCxVhM_FBMdTDA_mMyD4k!5QGYZ-)M?tsP<_CIGgzvVGRUH~GaLidc*cBOOceRy81JprV))p~+9^jI4<P<l$kmYw13X&z(S'
    'r=~tUd8j4u5w+=MJsYbL8_N(Ii<ZrMXSH(uRo%OGr^$3sp5$WVN2{8R?oWwXizt=>WgLWfr+iO~AYfhbq}TYe&k}otk3BMpy~oG0'
    'unnTHOpP*_B8G47y+8sjpQx@bq6W=(Pbst{TJI*^Rix$t$CFeI1j6q{*orn&g)=0anZ+`QuaoM8GUUh^#4(u2HNqGY<lJKz(kG88'
    '!5fcX5Vd<c9x{Q<K6Www((!vIa_8^8VE$bb@jf~6Tvef-(05Hu#uE%a=@q!}g!Z4MWi%cu?PffG{1Sv~&AH%0dLxwb+CpPeo}N7v'
    'Y&FDW8O3CgV|o#h>-axA+bH?(t^1tZMpg0?>+El5)9T@^%*$wib&dnUILoXEn4I&*kwE1QIlZ1W<|_}zqXf)8QZraED--Ym#PK!c'
    'su2WTzpySxjAg)ie1RdO4#SMBI(P13RhEzE`trYNpYx8AH4#mkgPrf*H<!#~BlBhN2q1xLnSW&9&{jTuWWkkatBp#%&4&P-Tl$Pu'
    'Ho`Qo-I)8j<hSF)OFZpNIRyG$`K3yw*FGt(-g+-WKagd)U*79M&C~NS$b~jgnBxw}%-?s?5|;9glP*Mf-DLu&O1T}B!_f31jo}nY'
    'sdnRB`;R1*?FB1YWboiX+Bw;T><u4xS$)jtd>x1>_tc)f17>J<T@O{|vQZI^kvs<5>vS-2j+CQZ*LT9?9luiKlVlBpxx|s&{FbND'
    ';=NDJ$3GX^i0_>dfnq&^ky?WEhEPxDuRiCh;n{&OpK7o*QV#zSi8G51&<Lwz14O`lEixMG8hadxd2*}TFSkPGtGwOwIE^0hQXWRO'
    '`MA9V7McbzmxU%!!qpS$qY)3>OkRkhKt36pN6vS~7R9QlM|MQaO)kyhtF?NahYB&{l{Zikv|n-Ci2LBX@K1umc>mXO5-lkdGF&9r'
    'zb*uPP;&Tg729&7I)Ke7r01Ob#zEQ-$%ZQ|oQJQ|K^-X%0b@fIfeZnXf1w@TI4Xb+Y=2}DY<ip4()C1yur^WrHX+c<scE3;$Lxof'
    '7!7N=1Uk6Z#H6-91#{<N>p9_z9R=HPF0jnOxq>Lof+8BYzSg_FNv2~n?~v4)V6LGF8nglI*UvNi`s(xNCPUcne5&s9x2Am{SiB}?'
    'acHTZn`lDI^`Ar-2_p5XDveIXCeslNG`3UINZO`+XXDygh0Z5`A)fX49g_30_<0K`41YIX247?Z<CH6zvpbrjx^1pKFt)Rh;2Ni#'
    'fNT$t@q8B;!q!t=*Yd9qq3kb<{3?*^Z<>g!vNAG=l`SJNj?he-$Ih-V8|Hb^6GQKC?9NrW*%2NdV*`q)p*6-78nU@N8Bi!z+|1CM'
    '^m?R3IlC<c<cwSxiK#VhW@E7m!sIxM=0?*}4n|(S*bWls-VL1jBMPmNp(+%!881M!YPcP-E67)OTmhGLuO<-c2AkEP1#FP2V+)-@'
    'vYm}Yg{s^vd;KW?PxSre_|&H3t@7WrQ124+@!EOI@EtZdMZN<{SgdNx3652|h-CkQ{fC>Jtc6$2lkejZobNtkyX%dY8qcXkiIVLr'
    '8_*i6+Rk&mKd*oLVOGA@#PQu_;4R82v;Y?}@G++4cH$dUWUkCc0&sL&EP^AW<{Nb(Q&%qr%T%6N%O>fDvV{zM%tEmh6lS3lH3rin'
    'EqSSDMLI!YW(naGs_B$SCyK9cLIe|Z&3s5F(!6Fva49M$L%LC9>y$Bxs%JuiWR1m-e-WWCJWZs<EYd4Giv^A|-ha4~SgGFKn5{PX'
    'aB_T!3v0dgaA55}ObV-y3F{%)`ilr_Z+z+NgwQO@!h|M+ad(Xdt@L$DXf-zMN%NBTEa}C@_3a<RT|LH-p5QsTO5AoAzP<FERr2NR'
    'FQJHR=?#K;=`YJrh|(Xn8!vDcd0<njV>Rn1_}k)#{Rt%L#Pe|{U9KY;>B+!?B)#=fw0aNe`15oMIT%1<%39D{puL}UTmYRujcRP9'
    'r4Pz_LpIW)w~@_AzZn~eK-wBWlICF}En*uP22mXNyNO>tT%|00CSJ=ep_qE@%x)QkV(vtsH#z-tcJo_)CNnPp8`-lRi9ff(p9_1Q'
    'eK&nJaEQr|@0I`zWmHcgc81A!^%@1Hat%8x@z+i4uHC=Hq6yAJCT^B7Zw;Mo>`0J@eS`wn+Cp}u$lXdpE2fT}?1+@RtprD^VJ&Cx'
    'ubRM=$+=m`qy==gu>~(4_OLsq)|RjZGw#+8PU&>)UJHQSZ5<#$m6iK&b$6ei3DbgD&cepp9kqnO;&o@owilzoRQBZVFwLDB2BlSX'
    'T6n0M=LR6h)fVEYVVyl}_Sk(X2P<m`^`^bHG3)}4wJC%qS!)TqkTh!tp-@$s!GVRSfUJ!mxB@C|;QQJ2)tAaE!*@Sv(M^-`F^Ky{'
    ';afs*d<JhggTS^BvLnYY*`=0r;38CT5jD685jZAKu|V^i^oaQJ4P+oKpgMwq<jMHzA`qgjuPXZBtmU_F?)8r99a8i0$cOq<IOUeG'
    '49`tNF)B<=OTSgSk-aS~zP1lo*VN{(B|W|)5NLYJ(TAA3$++)c4*Qx;YgK0DWALh526a3X37pBnM`vIaN|+ejC<#7;IG6|NQHy@R'
    'N2`y9hbClL$COxQ9laO4d9VHF4Fa`>q;?bM#CVx%t>Y#_+q)#y)%_9fA8!0;%al(7k#TilM)i0^3ESX=IF+Rxk~*-6z%WEy3`6gd'
    '6m9IRl7sc|6L3d(kIOM>4n_k##0{5ss&cX%476I^(H;wcQDZU^fLaUdG7x}a%4ZmW%5+S}l*bqVk*4+#0D@)`oG-*Cegr+EnXc!j'
    '|7%B&&PJ5R0{h~K2v_Vf7+hY`66Q3-LeyOC5f%j3{g6lha;}ySFB}*2>ODRGktwQm9ntA1k6|gM=N}SAQ{2X+n3l9h=%Kg{NHMK|'
    'ay%+)C#&FuFQ1ctyZ)-Q&mp@OHi+CLQB`6sNt|TkGi<GDKK|;x8R)#OOa({Z{0eD9azK5O`NQW{FEW!zqi<af*-3-#m7+8qM0wly'
    'hcMU#+gS68o<r(n(<RD1)n`B*Y6*NPPj950?0NB>wL3qY;=X^B4o44ERZc!Wv9ethZV?!$>CJ8k919!Y;<Sx*Z)-y{<+~*gQES!P'
    '<A4eC-8P3wSh<BRE4VROmS&aOnzp3I!*-f9nJvL_H;~kJu_Z?CR*=m2>F&GcbQFT<5JVF+hV2>ok%uO1*qSV&0}f4Cv9(J?#~E%s'
    'spIbaOL{SO=|x8Q-}Dn+F^v}1LvlU_tk_C?JBG@XZ|{bNtnTEfkf9eppY2`68b0g<#xx4NClMZA@96hO#?bOTFbhVz^`Y6k2G`$o'
    ';LB9a@LzvpXq3~o5}IW^wy(fAgTdA`&v>w*jr4r~5NmrY-5GAaW|4uaeF2RGG@@3^Z^t6+Xs$bB-xXh~Q|c!ND)OGYk>%g`Pr?hb'
    'jiMS{%b6Hi<D=G)SY!x-NH@aVUVkXByw~0d1B|e0d3P|T;c51H;w~VSyHQ~P@!EGopmpk9H-J#X-3~g`etcY#p`JXt>|--cLl!%7'
    'lBaAVRHnxznX-<TJ#?mAw--^^0p;eRoArZOEOd8n9a75(C~0S-$j44AP^+dlx9@L0eE9U`=i}?$3Po0tJT#;eLUCwe`o`=SgB+9C'
    '5eArM(AWi*!84*5TGbn)XjPQST$5AFqe<mrpn$2vzm`OnVX#g@1{t=>LG=P5CO#>EN`aJfI4yDUodg56Q$q}Td{-o)=_%JGThfaI'
    '8LvFKbI_A(vzy<JBZy)-R3Su9amVh>^G1a3TGra}?tcWIg$x2e3RzSrK8E5?J&NjY@Ci3++6v|_sF<3JO5j*lsIMPM4faHKzPdLy'
    'tG@b|FSLwk6xT1jC6!IQtW3GIpB!&1kZ%Sk7i3m}r-tn>-?$1>2Aa_p5&!gFkW?w>!PbwFwZEb?vt3|fxC`uWWJs54DXxCV3o;8{'
    'xdcoIUjN3DPS_Rql@LN7Fwyp=mz{LHET;ClleZMj=x-uvNmaFP<SlVzJ8eM|oG2$VDEK$O2&Jt;Yg~mwsM&!pOK~0V^PMioJjaC>'
    '+79HdkzjY2a=)SJpr!kQs#z7<&`llF31rt_9X9&*dc*!Z9elHO5X6t#6K)k5^Z6mvsUgKo#%WtR(u|w~$Z4-f#W5TA${qtxvG{2N'
    '42NS%hEY~+6o`j!8=yFuQc{#-P=A2~asO!p498?v5qg($(u}72lW}2Arm9^b&(bF)H=;$QJG%1(hap#GN<HkS85u2BRJI=~{4ogE'
    '=&D6Gr~ub(n?rB*T5c-zV}9t(-QG<DU3q!8Dd-%opr*mEyn)&jexCO&Q}u@tKY^ILmYK-%4;eaL4!1WG8KK@KL;Q>`c_uPFsym+Z'
    'Dim*-R!X7SRofN$7>=jlA1g2imc>}g)XPPNuyYwlnR?vF2zCx*C{ynr83E2~{AB6@A0y~Fz4G(s+$Q&dsi|jxj0l6npw!e$L1uun'
    '8jzZLOvns+mV;4K?+tx)=5Y{S`HuGzxsl?5kE4V-^vhY;j6hGCjDF;q5Hhd3O+ZmMzuAP4JGck^aC80Z?bnK1It-Dvln<9ulID7W'
    '2fnf^ukZNiMDeHVD<%6Zg&y=YEhD47ZykZP#sJC9Fhk&MW05h~GBycln3cBR=c~Kxe`q00Q?lvhS-lDRcvC=Zk8VN|Qy$Q4N{sD!'
    '5>R5QQzJiry|?az@4`>c6X=mE=D7IpTHv<69PlNVgD(<05rna3hy3qn=#(lAHN*Jx-G4S*M=s^yW1mXxps-UN!SS_Q2qe|^t0PG-'
    'a29s9A_zNgbU0yjQUEfx!V5Ox?tRV60UkiU4go_Im5!k+NklC)tAJCr{xzHYEoR{4L7=93bsb0tYMk8%G{!pb(E%eH-vPy}x$Eda'
    'kF(<dSHc><(FLPfuYsp}N~hth*G~1~V(ER2qjXwuOIi3hnBx}XyBIRYeBBWSbhSewgU;ra9#F`Q-{~O)&hxb%Q2cG)>-pK)O2u*f'
    'TlYD+heQ)?DGwtnU2Y4BneL9yk<9>Hy*j#+H~Ts^t@W-gskR}j+XE`E2XbE46qgs$Q&30TY9E5a;%5yfxcnFgNEr66CPM1Y6MR?C'
    'ktQmm9i%?oL$-O0--m_O!q$((?yK?TeIvkM-m?o|WD5u*m*%|8KZVzhlzK6>H4a{Tkie8EAInLvp6-qrPEpipe~jdhB$4d}EAZ=d'
    'lLlmW7Q4%rN*i~+4z!4STF$pQV`!IKPgKJRqwpIKQ224(3x~*ZbUCU=`85pYvhht<UeD!b=ZjC<N9dZN;j$mdVA0mHs?fAOCzhBb'
    '7{|9Ae_=m4p-eZ&9Qi1UB&5FD%n!F94tplZOaHxg!j<bgp6$8ch37s7!2)B2_*_AzaE}e(W-y+|WI9saag4^4|9BsodFPS;u0l<h'
    'iK;VmjYNnSp)tt5mN0~P=@|nxAJYs4bG0elu-qr-`D)BE@S1Xat9&N|(O@lW^@o_Ju$l<qI5Rt|e9}5XtBgR_;EiiYL@ST^jZ`nT'
    '{Tw<ASGM4N5Ja)=CHKdf_$caeYrrPV;V_xhx(;}{JnafY&*bB+%oU5*d#sphHbu8(d;@k+teSy37*dX}reZ28zSHIP5Gp21<)&It'
    'mfW7%WbSuNzMRP&4cj9}NNz-V><9)atM@I*^snhO``PSlhiM4UV&OsLGz@uF;4lK~wy`tZ+S$V*wxu!N#3D?m3C9hhX*jm8C4PBT'
    '3L7CRY{W)kCnFOI%iEU|sA<DBnsd3?`gHg^=CKHJa_Fyz8YgcKw%ppqnL~l)^kl^ARnONF5WOCvoT4GL4&Njg0t3rB6oOaKe|&g9'
    'yT1BTy8mGAZKLG;{{A-|qPw(gBA~oo=$j&-5i&V64MOm7@es|O^jaUQZ_zPiyKV@pm&)ZrXr_#JputdWz2WR1(mH=kA8OG9dPt76'
    '3FY0sDUY%w+X?57@*nT?x26=@1M+%JQjP3Fo<0u5$N<F17(_)_^pEX>2sLgsI!dPnyp)BHqd#sjzP~49%;u^tP{@t1>iYEU<0pS1'
    'p0yC}6SGm!L+uGvvjZuEJ0XDxxlhZ(27TpCQ0*wO4Jm;YOc_(QL&rFB1cKK(bd=?P{jCwwUGm(%p_(>DpWW9R${RS@^{@T@02P;c'
    'cK`!U*CBM_W!5QRDcA@_!8rQ|SdFXm5G?`n_7X4%yZDJa=e-*@LtDtg$p98xLSqCW*qJqkaLi5&VsFsLgvZ%1!fRrkaqI|_w~>Uy'
    '*~L)Kn&F-CGmtY<<Jg6lS)({JV-Q;c<7^0Lq(-nMK;Fi0X4vrg^H8j1!yNCc@<raGgjzBvW#MBfkDH8dE$JX5-F5rU{v^L%eurM;'
    '-dj-Al{X^{Cj%DTd0ncD&t3VxHz9XPA$A?lmdc2$?d5{Z==#87!JO^oviKrUzPJ7<3Opx4aah35e><FpK2D^?znq7UCp~E}%=SWB'
    'kR}Hs?EzLTW$yNT?3Xip6N`benmn8F>J?O)9yhf?%dNk^T?*-nh^nH<Ro1e43{)0rFKwB3?N(Z3(#in~6=}Yc8=&y@W;m#zb2^^%'
    '>Mb<aQ%bKMtjUXMUOzm>bDp4<wf)2=nJ8GD4MWsynZ87E?f5e2@D}^uG~vmloCdgAtMI3YLHRM8jf9}sVipn<X(&sT-7?&!V<TIH'
    'VY;Oq>!974;wb43dV?VqUA|L_Xu4ZBl^6%UJKvq2(7i1CG#e*VdfXx!vkJr!Yhmqqcb=tEJ9U=Wpt)8Zw6O+L63CpV18}srZbkqI'
    'EcBT$rPitkRs`BQyrhB3dXNRnxyv{U2sgR)<zab8ii5kKViBel|Fqsn->Y|A^f(ir5aGBr6afMVLD<~~>0`CRpUe86iwZ~po<6Z^'
    'O{YC<mdwVk*hrO+RKpPEJGjDzt9%mpm-nt8eQ=|BC}Q_7Q9hHOd?9<7D!I1$B&m)Zjx({bvlR_Tx3lE1vBql}#<_0D2F$<WRq?@i'
    '%t#cxEIK-Ur9~%)&(`>(%Rz1YZ-q>*hcr#f$9iWqr?A=W7$MxLbTm0$zp)Mi(*D-7<nXsOfyETjV2X$_^?Q(*m|STH49QX*6Z_@M'
    'mnNZpo}7<)%3DBTqFVDpJ1A43UUl&x6tdh0`odj3J_Ol~xV`Dn!a$frT1z1-7$%|cT10lRjd89LuPVj}$<YLhB+GRV@ZPLk?`RK@'
    '@l-q*!q!vpzkJ#2aKpzxsxmTiG!?BPaXH{L4W2-Or&uzWqbZ?YMyMnsvn0oKJ$&~_sQq`TJX$0-VXzTl{G!S7===06r_&J?OU9lZ'
    '&3xAQcu2gyY_z{{7fHWdxU#zbTq>3p>a8!GXy84GMfNJLeegJ%YJ9eA1lr2Ix3EZ|w~8DOh!nd+kh^{FazJK7SqG%xJ)cQvx|K}r'
    'Ker-$v18X0M0TK}RC5-f+0Ee<`54Ccr1!Lgqht}>10ie^+e2XF64_&5)C}yqV|)dnD0ENPj6}P$eSL8#{G(uyJXr*x7`?q`^@+Os'
    'tB63MIy^uC+MW382tN@zz6gEceGq=+rgK2~FS+WM(`XSc=HL^R9<>!e9;Je7GERkqy4W=-asHNN7AxO?3qgt1p%wvclOY3+{*H%+'
    'i878L05!OM?2uOC=6T~euCF_9RnEiAujOqa^K9MlF*mW$JT;7LH=dCxo{<@zquLNbeVJ;WMxQpPyReIGB<k=uK!NZ7{iW)*Yg~lq'
    'wwzrmx11p&Ww^Z$8FjCJX%01GHwI@PG#nTXVfL|Xcg7v#*gJQz5)G)P>6tmQtPNzYtOGI@hh(6beNR8MyR0tLw@Duh9+#stnD9n8'
    '@R++9$lj~rXxcF}KFx%qaziBlz~1jdC|zsM`}ykjy%y3W;l<K(RuRpj(!Qt)Y-ydLmX4YM@B(LHXI2^dP~hz5x8t68S{eY23hjB8'
    'zUI%Z@aMt~HnF=-v}SS%r8H6z+=Xl@_-^h>X2+$`5gUSaGcpA;q+8<=6sefT7{wHZXm)?wa0_ZV3!9P9QA-F0L*3c24NOsBDr3{`'
    'FwwkZGsg%?u3*N(-D9hl15Ac&*FkU;Qnd^M025Ic4Xfd_Mhly5Dl6q+<xohs;CBVb+MAGWaqdczk1K(~*20r?0m#~qfU9Di8|g&S'
    'uoJ;kK&20H9)$Pa^_{Thvbdv!T6{}c__&+nCgb}XI>?M~r3B?(adq%m^;Qd^2zcE_iA-I27bPKdwzp6s^H<(MnU;N%cG_C{`()be'
    'cNut@^}Mk(Mjab2Lt6raxQ!*jhVA-KB8-F)|5;TwwFIoO>K0NG5%4zSSm5i8_}4JlIIHwsMSZA+OuVdgu{Bhdx-&t(lRh{|)$=|e'
    'NDXdv0fu&N!|%u%phM)l0R|Xy`&}?eJ!aC{It%Hd^f4c@@G_ryOQ?)zCw9CICp64@v)KuzX_E<stG&VOhL5?igu>g}RK9<S#b?J~'
    'ZJm|4l`8FB2maDsl>+{%-}Pj1lJDYQn(pw~KV2Sb+SPwKN4u(xFk5}78QS(Hh+;{`jd46v`SZjyOW*$FFJ%sYE}FwSWW7kcf{5jK'
    '+m0R`Yd8Y51=$DfNAY~<_*KQ#G0fZ9%?><BRkXde{U{}vKA@poi!9dQKHQ&!%@fSlvge&>_daD~iR?07$f!pWOniZC+)7A;wFyGV'
    'y^(tgQTB?aROMxG5YO4t>tvJ@f{>8A-gxO^o$68%QxZx;tVrfvY(0T>Yjag0W@IoPjrhqxJUQOhi6Mi(f8Px`{zE1_?jv&vG%c*M'
    '^W=Yyv+BvtBQ}RVRj8{O3HJKdB|{NDC#J<tGiO=gZQNcSyRy=q2QqJkU#hB&A!!YJ<5wUp`ypAzd!Z8ASvlqPFeR>u#a3K<g*PFh'
    'ec5KjGO-xOcFQnW;~G3CbmK>v#hu&HcDZz)tDKn^L}#qvX$1{+s!`u!FFrgAs4vAcf-`OuN0-A_AU|0`#J&?As%c7;!yZ3T;+;)x'
    '-v{+}R})CAXE6*Q4--FjC{}J1LmJML$)#c$hDOa}hP@`-`iDg#c=|_QH>LbzhSL?1lPrMn80ntY#n?Ev&rnja*q}YdR{Xdjvouwj'
    'r7$Wn_GAs5FkQ{{vS0PMh7qGZ0%1h6GXRbq<2?dkFl%-Oz`=yxBamLI;7V-O>)NUv1D)aJ`vfu|sTmy;X(i_2I{ED+YHPPspflE8'
    'v8B4C>x0TEq$mnhXp^7y*vgcQ%w^Ur0(%L{kFm*w16pG<L4iV>&F7uTYHl^V^Gi3&gohZY-yhLo<h;eIJJ}AKP-WrQ-)cb11lp*t'
    'zwt7nY2#?jC^Sdj#uN-}y*Y&j%P1Cw0NElO#em8+E`>ncIy9||{P#(;Ni!SO=S`%su{b<=TUxr|J{n+N7T3%a03KY%me<&{K(c@K'
    'gB!Z@M^D68o)^sbr@hWSvT#0+o;c3rW@N0-Ga)eEd<24Z9gY3r=K9y$uO~0))SsWn5ln8QGOlT-nG9Y@x8Zin1f7g}ef6b5d}Jhv'
    '#jbS1!0%91^`ml8#(PoEdL<GP;l>ls*?W<=0xFhdTt4Ie>yQuQyF~~M-k_)4ruZVlFNycmL%mBa<F2H^jp8jktw5Vw?F)rf!rV6j'
    '>>5QsX=0-4>N6$n(8Yn2&XYSA$Zr7@%b~?)DP3$jD*NC@^Uz(pzT?MNzT>?_uI9+>Y<50lf%7e-7!08C#hJ)SuF1+~9F{Nbrg5-v'
    'SKOC%sXQl$MqZYm?6$T4NcT#6!AjOBcyLI?aJ~+PWzy^QOv=QpG&spYxfY5h2k6<)diJUrP*S}g8sTlm3q+i}z@*mV?C$o~9>W}E'
    'ViwC3S_5{;2M8vVkVL)yp%;#{BX+8Or8SJ?;>g|<TlM%XC!vxY4oB!D>9sR5tDXH?mo)o!-2kRc&CC=g^(Py}HHXD_u^pJ6da=DF'
    'J(G9s!SIQmvKbg_gg}S!K2IR+YQNWWSAn}mOz+qkw>wJX))W?d<90`B+?vv3VBGFNj9Y&+L7>CmxZRmEZrTyBjC$pO*>;{*B#%Rv'
    '%c^A8c~PzE!DCCUf=zI7e1RMXn(_tmM$GuVK#oIf2-Ye2yg-gaN_indBT|N6AP1de3#6a<bsKxG2tPXWI4IvPkl({ykx+}*Nj5(5'
    'Y*o|o16z9F3o&=o+3DrhpYOJi028k&0vtIvMdmx!z|w5>po3lloFj5*8MF`0lbU!h*%0Ao{U8>*w*>MeYsYt&fwwr9R$DwLS$SFe'
    'Dhf0f-xz;p+qf~L&|(j_QIYW7b4n&1^@h_RxwOumH(gsh$;Qa|oV19<@IY}yF(TfsoR%RDEYag-%3e<$>Ohgj+#;p~th+l5o3o|d'
    'E(yjtBG=%^xCW2<O~@+mBdAK<P7<8%C#hy&z%J9VXFO&_6UMNaDW?+#o6Du(*;k&=SH5CoQVvWH@WYFx)mi>v`{cN~o;OX)$i!!L'
    'C$Z|yF(rr7cYzq<s(ZN<G)iY)@3buCe$*D!82d0tZL4ux&AG9jErlT0dW!V+!>oGpC;34Ku}sIt=4FjRw|5}Sc+F0BC)a!`5(FdL'
    '8AT+b%IU+~&tI>zV?wStUV_?&$)<P_{|LhGM+vo97jy9G@J9{C@A_1P*?M{m<Vt@}hCDKbJTifNWGRvFMqWW3@jRU-@IwYpMx@wU'
    '3L8Q|m$LzZ#$9JW2yk;Y9^kl@w!>LJIKB5?F#oPcF;9<oZ_ZBC4@oKZG6;V-;X?BQonm`B;!D1CxPyMEx|pFGL@cxVE_nDu%;VD%'
    '8rs`-M3sBsx&Y&ADdAL4%TRV;$k+VAGpx6Mv;AwxnhewQvRk>n8*6shdEiHJxZUlp(+h?UpFhiKwtF-V&dgckNewNlp~hLveT4<@'
    'D<&f}h_As{SO~tNB{1H;!lLyREgACm6&9_pup0Ubi;J(Y;C+SiS*EnmenXAxBm0W1{#ClB;VAm>j-qD5y%WOM;3@hDo}vq|?7SZ&'
    'ES1KU3MAFK%RZLYMbr=@a}dWk5P8QeecG6%B}3jZOP@Ao={Jm7`dng`K77p5yBv>ka3zv={mpjwlzT*C|0)V4g*jC^l30YkCdVYH'
    ')Hr9cz*$(@f4GuPTF-7^R-2rP>T#zwP}W-y2g?4#Bv3##<ssPmiwOF{j6Ips*9qWQmIVpNw-@dj4NmFn6mTw;qs-^4hiE2k;?Z7%'
    '<a*mMm?xW&{Z%=c9?3idpM~#oW1+@O1O&0((ONst&O>BJX(^QsQsYsrwpg{USDsu>4QnsTaH1Z3{a^x-`gk%nOg%C~Ju*sts$3#}'
    '{u%^cZ=uUFOML<QU|7K_oaM8tB@~>w?<Z`gmsTwss}UQ^5F3k_jd1+gqq~etU3KnlqvSwP{;L+beQG`~z0f-Rjch0=nVbxQB3aPR'
    '9hl@Q@FBT|@|^_)R$28NAPQT?$BUrowm)Fx`q#nJ2cgMypPG+FJ=CAVqPB#EG#+X)=xKvVJ&<h4g4w|;AoXc+ys8VoaCfUAB*NS4'
    '59N1Tk4qxPHyA0GEnDK_dms%{6V=DkTwlie^#kN$GEL}*44nK$v9Vyb5T78<#EvUl`rK(^rzOx+)h)wHHXMyjYi(qPd1R9LM9JKJ'
    '@5J-R4{mywt`oj|PJTGPqOklzwknsVM9$^sWL6YpC<0Svf?*ftA&I9|;Kxi>uKy&$NT4j)*dIQZqspqnj7zL<T@GK9#5hN>lpU=u'
    'uFdN5OESw6RZl4$rD-IXEDt{)bZ9S~-$6#qWzrdxaOKo<Pj%}kC2kaFPyt-m4<I6+jLjqGJO7VjRn)5hM9d97Do3E!b<_Sdh#4=v'
    'fQq2Y0!&tonamK0uh&;PF=d{(kyH-Z_ysM+=F`P3w9wJ~>hU0}iDQKVUpcNCj7RLGz;tQ?Qx2Ll60~w)J?((nD~6X7cGBQKrGVN&'
    ')H4aeO@ni3yTo|Mnya3!tU1uUZvfcimFpn&vev+Y#};LA15Qv<{5T~k^)aDVr1rO;;693)m-5OL3+=JuM(-2j5wpOF#ep=DPwreG'
    't5~rd(mvT!MW<UYc0W50!h7%fPU!xnUT3aIt;PB@AD^*VB?0`wnKAHK<Flm3^51jW`qrnGz-4iIpu?J|-t0Cf7G?uB0!a*~Ec*xM'
    'h^?-V=nmjW`ibfRGjrnMJA@+;%ILDrm;btrH`}=B9pqIxd3orQc2W6gK%mV%uj|WZd7e~E@V)X~p{n<a0+ZvraEPdz>g7XV!r;q<'
    '_jflpGp$uZ1cbTej6)%^^{K(MPl%K8k{|-__6vi++)2zU7t`ACsep=%9DO|PI~brenL7AZL<yDfHF$U0=R!d7?%x{Mf8e~ORvs7h'
    'y0wx;L<FUF6#-Fi(jQT&;Ohv7pkPBpLjcg3#X?B^-4E8T<9&Ir&uO27SMYOa2UXP50UU#){%w(=Dip&xd?2-IGkf0w<UW%4BS~j_'
    '!Ky*<(qJZjo(<1lDjmo9I*_yO)kljRU_%Ew^=Rv2A4HJj0U}7&OA}~Nm5UNzt`^Q(i)EVfLWT(LLN?!qzUsAdPsVX+73{JGfNjbM'
    'HnF=-?dKQ{njWaFFPj^9Pg0lC-f15K6Wv%3h>+3;f4Tjr*b18bs>S8@Bb)FpYY}=-2M3N<7}FhJ^UdOLEZO=5B&^CU#$V+BiYUHL'
    'ni9B+qnB{q)#F1DMklGXP?z)Y>H8-w#<v4xklD`L;!sxx;dImu9_WPSn%j>YP;%q)u*U*3-ziI2F|?ko+*RYt9(xnahfLfob>12}'
    'Qw>27{DCt4C*5Glm2AOiN}zucD!s@Yy)l08<sJe+cW0d#pd(UWHq>9Zi|mArtfoH~kxetgKU+31Vf73E2uA+?8%j3~JMgXKX#cqt'
    ';fo!+o*>fHic(2+Gzi!72lcl1LLx1)hva;MqGB`g!y#O#s0W`?AMeThZO=Y|p{_W}F;H3oT<Xjw6Y(f37etXE^POeH<E>tHdWq!N'
    'SZFSy>=N@ayZhQx7~NK+7+szR1M9m8ec|o)KBb}4pg)18#&@&?t8nU3QY&<v!+98Zt;6_Vzuteko>ks%xBE$lbe5Ej2|P3k-2j5('
    'V{(Tp2))V+7ssk)Q&5y_jU}jRDorIQPsSD$glK#F>5KH7*6iDD33c?eF8!v(I#18Xl$P3uZ%>hMaxtx7G|#MmPOS+&T)xH@TzS<N'
    '7m07WsBTBjdgF-*d-1+djtK>xO!@`@Gxly^z&p9Pm$@fC-)V!*l3#eC?LgYwbpLBIAGB-Cf#SZPGXQtB@5V0<9XENU!**r=$nHiP'
    's&(}rL41>5*Q1)ZE2q;0oaf*aD3sbu5h{=XW_;xtB=d^%4n1pV9zU-o09@kARRAjBY?lLY*(+BBWYOQEyJXv3vwKD=@^LcQCvBoJ'
    '+h8a;U767lr*gvpBs0!~H6(qk8?=G3HFxU+JiN+FA9_6^kgNw}z@)nj%)p3qxbFeggzkopi~C1ur1UVAvheZS<(5#m?9S|@%*EV^'
    'K<8fnIlK9-cm@By0BmH1^SE)^xb);&9}^#6pN*l5YIofkW@HLxWCZ3&@#ev=p&Utx#og`fMvr8ko{u>!v;oXnbme03Kut>?rz#};'
    'NUR^c>=}s5-WW%XWHr1O%$Q?ez$;Ll#M;WgF6}4B+rqB&lm`;01<@(ebn*@j9#0<$#Zl8ic4U~0_A=#|2U|Zz*20R?=u~lnq>B5?'
    'pVGrAnEm*)AUb%e$GRZk{cz*QL^GZ=0d~B0v|QXPa2EP=O)bf&W}CRNU>nlI+kUKgURGz7tj{#qB-K{2j!UA`FxPiHjTN+VLQRr|'
    'ESv^M<tF3L712TFyf6>Ry<%nlvd=>V%ogWysjFA#>7esnpvUE}T%p%}*ExB}nTvJq{!p`)Np6CM?I;?Km2&jlgcajO%I>sUFG_y>'
    'JiB)Mz;|VZ^-vZv@adYxR#5cOPSns2)XGxq>#NV7o5VhV=&CM>w5EMDj=aJdWRU7hOuK=^d<OMYDK#HH#a7J8bcDr|ZODhMqskj$'
    'W#PMbK@u36Q1cv|oK2w}G~T8YIBxz1j9x2;(+MRzmxIc(*5`C$$<^!Ns%M?s>4cQC<H6NbwdZkG;?D8E>k-{0=HqYnwWn}3tw`~m'
    'hJZz<o{MOOj`OSp47~PJ6Ed0S3Ge+&EIvE_YAfq=D<$FGCr3MvXKi<h59dDXv+K!8{gG@#l)Va_g)0RBD8qlZ=Yj8wd4?-(+Jmgb'
    '4(EToD{Yu6R-jUnwIn-8_!NC&kgfhJmu&ilEFZm8ONBF$=xF%LB`O1lAdKzM`C&k!rNVhgbUc0K0$m2)!gdx51L7<c&7^w{FW-VR'
    'vu<Kapoh}A$aL@)WST~OrbN0goQXsSufCUt!P+(&8=cmGiEPKOUAB)-WG}>%JD0;X*>}L7<<ymMbv>9!x&PY3;QU&q;D`Ko^yqF3'
    '^y2DTa2e|KUb&2uX%;UuAl5^{JS3@{Y=0Gke00Kv$@!&|3NY!Sz2TdZZ0hKYi+5iOF2VAvmvJmMwy`j(SUL}h>iE?!Vk`eoGbxty'
    'G!b1XC*t7dP<KBq@aTv_lM&4^A7~j_%Ka0`O)pR4YL%_!K8e!ZFL^poR?Z32g)>i?Nl#X1^D|ncRe>Q`w`C?5#!JH3f~r|1W+o`;'
    'OVFO}UDYd>oX;Op#gj|EUnHwpwmfOQCK(}iCi(4Hge^A+V2Ny3n^F}MvGoTHq_*2|6f_Z9o~M<}4%zwor6Lu2w`5c%ug51r3#pk)'
    'GAbl!f0SOfk?eQx?2w>@Qt6MzucjBh7H0${u2#NCgmbZp!*s9fISJ)yv?Ov!&d0YDTZ!*WP?_@e4bYI)z5o?6o3REI)8<19T)s?A'
    'GZgNYrg*)TrAQDr&l|773}Hn^PNw&?RWwEzkS1rNi-ot&`~u=-d(RdoUe$$LUjtVLguYJre4J8C2uGRtSc}tk<68=1)_iRV4t%v8'
    'A%@Rq&<+c``B0r2Jky8|Rt&A;zQB9&gSG2;*U442v+p9FKWaj*$jQi-SG9}8pu+-1yOp5gmEXEU-v~_4Jeb<EMq@h0iEmm8S?w^{'
    '9kLdY9c*KG%{^C)Y1FF6X)#bUjX&@VMoka`OPKRfX#~dY&rKgH^D*m_k>Y;Kip0$%w9m%SK^B@%;2nR6@P6-Rlvj$LB-I06&cq1!'
    'NyFbBY}C7p)AwOKnZNDz#lRvsy~@?<4>?JL*(FTa^pzJGlf&nG#Spd})E63u!RArKA9oMi>C!#U#mB6lw1>j313`2a3p+|HD~pL='
    ';2EA4K!C9DlHn%%bT-QA;REG6xIt1=^}q&*D&O@PEUK!-ncu!Nn+q+ZXJa*sZ6L6hU68Tu((nwGow*A`=w**T{if?3V6aMS6WI~y'
    'F%mScRu4h(l=g1xEJ9h$`3E<ehwj?-9Y4O30mVz?>P^BZzre>PD%(k6C6Ph%8jfP(Za6l@2ETs{@Q);)?FFkOE`D&J=V!9T=;ceL'
    'Q8`}+<Fe_g{T`8U%!-AXKn4SI0)Y-z>V=?+TZqArO@ik-V@4|k<@A}XiXXe4&dHY3q?#fs=i(F}oiv>yCZguecfg4xfI9a}EdVx~'
    '^q_$^-lb;(KF^JM(4uIwQ*U1fy;ZEL)J;UfaSgqi0GSh@2hV#w9bOz2OX}8yrDWJmW}r)=ZVJPYAUKa2&}E_=E8M;Rs6|z#lNLT%'
    'szovE`wv$jN@~~*$!cS}>y1|%$uwiJ-g-DJ_8-P)(T8F25N!QL1bs8#9!Tly*i0<ddE+Kbe0$-p(U_FJj?SdUe#{)1P}4Z)$=Sq<'
    'g%%KmiS2nYI^qF^?7Ikk;n`U|)4kZk$rytj+vyT;<x|d+v<JxexBwW!)@KCnKHli@{CLC1>d87&n7amOWIXMrf$MVX&*SWAOVF{b'
    '@aMA5l}c7sHVU=V@Vq~m3}FDGP6R06>39qjaH<=Sn}FjrPRC%S9G5piwO<QHS%p^U*m1dZozsE=hq7X<0H#<nKms)Z0>yQ%1_PUV'
    'ZsvBDj0^S1Woa*D;NmWl#|OYK%C~1Xza5Vij!Ubewrd2~cK!6No7AR_VbMi@Zl#LY&eMv7-AQqz@OlGadV0XNzEqjOdy+jdUGcOJ'
    'fvRS73kNDmaGt=IFAcApF6H18=9k(*5%6~e$9JTTKvF$e??}=MoJF>LXD5*pyat{YfQ+qR$3ovvt=Q!N4<OsU^(d;S+Fjq7B%&6Y'
    'RluoQ|C()dDQ4j0K}a{#b)&}FeUNU6>xPky?|@>~+;w!I$Jud^p33To(X7|NQ$3~Aa2D=1`m(=zOOIMP4<FZY)D{Zw0f3LM4?*Fn'
    'b|U~hIj<dp5^cYL==h6Zo!k%*#b=(!5`HAs51u%eR!=ZhSs9s&GZcWPbj(A}ybc!N{Oc%iD-?d2elA&)iGz8NZWikIdwlggLKQ*8'
    'Mg(k4jckwi0=dR|e|K{;JDB_Z=MBQQh89=&IIG-c3Dk!$G-BxSb+`MK>>qCYXv>sO0#P2-g&FN1Bd&sp2>M6FrGNA;*@_`{R>?wr'
    'rn!isI4;LzuNV#V#8G|7vQioiXI`puvK$(;nwQZY8JGafWLN+-;nihSK#rf!kN_3`m?eH5!vRF_+M@wt@Z5$1h$7G)2@s2*`9@mT'
    'moPj}#w?Ajkj~E8x9VQ`kF`*Z&xobwa~o%28Xw(Z7PSbNj<GO%L;VozJ`^IlSwD!y!u3}wNgSor7eqNDv+>nQ`w5n7&2UFMOIucd'
    'or6*E<nvPoaq`*hsDF>46c{hGqjiUx)pj$2V7)>QE{gWc^zLFM^e87O`B?X~-eBQ;LkcLpTzy?$ZU1fxr2dNc$#epzI1xRvh#uLr'
    'H>g2&{q6i+g8Ky8RIk7B>X2#U@FOe?j(i<AC|I?x#sJIaR#6y`jqei0fy(o?P#DB*?g-6Fu3p%!pxtm)x15KW&80mHNy(YHO{P6M'
    'NeLd>W<T$YWjm7%#ktaSD=)_*WzN~8Ly4f3X%8N@Q9P5iR^F{zN~R@%LIyr2z1&!!;VlJ0tog?<EyRw}Qd-~D)Do-Kg(qX>P7n(A'
    'D2}ooe65>ArQS15Ju*W*GD}@?vD@tD4<*>LQ@Vb_Ir%{cuT0m@5;xpO@Gf}xL(JpTvYHv|ti3Qc8iXB+9Z2ujasN7KqjvXih^IpT'
    '_7D#D_70{aWc6Ex&LXnoz+Q+acP>aco)k$0bKIkX`4~hoDau`eR3NdnGVNxBDtS~M5ynZ60%K$!u6T2v9M^LmJUXUl3MT?Q9MJ$K'
    'HJ=q_65$+OlHsH>peH3#p~Tiqyh|j{vedXq5(8y_f{ZdEjWQ$pD06s;-La!sY;0#f->$cw6Q}jV2YFg15zgU|0w<lvDHlf-9F3I_'
    'b*8Dy$u!|IT=zO|F8Zn$5ns0JT^PWXt6fCExvX<R@@>4zMa7!u`W7VmHmh5*{9pZSfo=BfR*AouPLqEj3n%McZZU=VCSuIlg2O|v'
    'GvP$gQ^RUU>4QlTsWmSYip{)w-`U7wAppL6?LlSGdY8Sdg~n6jrBs??;CHXZQClgDJ33p=W}Wm3W(wGBHVgy8ZM<uk1T@=-9144@'
    'fc*Zm9?JXAd~B|)Gli*bfMy=}OLv9!Sa9j<C_oBVTt{(s@ZFlipyBIHz|=_XL>jPSd+$6TD`gP>?OKo3w`)GuNY<Ic8Z|<LaVgfj'
    'q@HRus=qI*JFVzxov*b_hcLwW8YwXCQX8oTte_*-lV|l5F)FC`Oa~(%B8+DQIumO@4e;&fubK#d{>sRl%UYAz^Col{+b1wwH3q5)'
    'E~6%@Gmw1v>>r-sNIKi#asmd3v&HHRu!G6E(`0zZ$Y9;k*sCUJ7{{M?fDuHmuRI{q0NFecOZd%t(bL>sY#mQ3()#ILKAn)4g^y@3'
    '0Yb#s2j0=RKz&w59U!Rs3@sq_VeRtnjCnj~{oq`u^NVLTCKeKCq0ZA^Jb1zUyB$3`8_<>NC@I3uCPmAjj|!|pU21P9Elq22(9_<;'
    '5aeYTtbyNHR1hwfMvAv@2yZA>ZWM<vBy<afQNrz;f}5OTq0-#EEK0POb!Op{zm%Wy)4kRCPrlfOGHi4AKOU#m27SmPgYpDNqk!B_'
    'tF4E;IvhU~d5(Fp`5myI@Jg0F#}*g%Ua)fGh>-lDK$hHRu`~a!uqN5>+MLtm*^Addk_nR-KG>*cTq^J!>3w72jEXf<g~Y-W^Z1wd'
    'B8v40=IQxNX%yN(F}2YF8P+{8$qf|p-}7Y3qvb6ya1>83#^@_AWA6eK=V6ntS9e#pGyC@D{_4Zk{gwXE9+Ba2ilmb$Bi)6Vdrp`<'
    '1<+xfi%4^HsaniSH@C#D<7vX&C%<qOkf#;@T?VGUMDQQ^3rCA{Clm83gKh0OT-@6m3{hY`t?W$@cos6VVlmX{tl<O$oowV2GPXkz'
    '<j7Qym$gT>2!l<qjZvB9WspPbp>)xuC!;Unqe9Eepx3lM3bbU>E6tE4Lxp!z7B$4-u!jNBb6%1y(y(FjDZf%N^qm$DT?D>5cm`gi'
    'SQ<oyH$t&^=`cN869%4Ztl)Q27B$5F6h#Bq&ND@1S1N`+va>MI$*#EG#sZaFUIsZd3nd&5MY@QG3N0^#9$Fs>nw#wQz^1k@gx<SO'
    'F|b8WGLJzM-JO<24RJ6Tpg?q2>%hhJ4tW{m^CeRp%?p;Xba}YY4rP#c*GrUPf9&{=sKj;!(Bo1$g=FnVd|Gd$m)AV|TFk*`WvA2*'
    'inX1N;Fv8(0OD)9Akh&d-$e;jrs`#h@8XA8TtB+jEWKGplk0IVKE3;-Jrq402qM~x!be+YbyjYHIi5LC(i`?Ie6ER2TMAj-Fj>i7'
    'i^v9@v@e>@s$xvy9ZYEO^4t}VWDL}M<bkMi-YgExwf)xdwXF8-=dbt4-Ys3y<vfU!vr$r#z4kU0o3?6aXpdUfQE_D*4qLaBAr=5o'
    '8FwV@va=0<cEV1wjPSvpFPIc?zc<1KOsT8}^>l)cQEU*-yPe~h7e<S5jBG#CeY1AbK7uY@E{xc2s@4Xj!-~YUj1S6}hsn`lu-*ib'
    'n;<Er(n6i5=QF@6wG@A7g$|b4^a>c>d`OV7%8uD6XOYoayZ)1q|G*jKe)w!(Uw!_3KwVWBIq~6T&!~3uo%6y~^g*xIT7SL1s)e4U'
    '(MK**GqclK8;Ptm4p6j7v15CoGb;uJwMu3C>PPJm33K#-IE;1t9}Z)_o)1ZzhstB8h@_c&JS4@|@OO8PzX;Y}!ytKyH$kG$^*Adt'
    'FL%;1GM5L=6#UAf5>NHLL>Me9m31_kP=dvaAa1UIz5UuUil6{JRvvo+2hA~%punsVRX}3KjU_5{x=}nqqSwlO(%`_EhZGdVYvK!8'
    'aOil~-ZqLw==$Y*TISiGtCHyn<v1Io@S~#P1fd5p?!>3<7T1t>rR1eh(2jN=%$M$zFAh*+=ew^0OYPMgE2#N%-hlxvf%aQ4b~U+K'
    'KZwQRSSV}9cb9>;s7TgCD2H6^EPt`tWQL!JHK*-}z_?E=|7bL2!=1g|hgNzmvrh#76&QUe{2gq5@+jK<zRMmhUMBm_!(g85zDjOW'
    'J4vf2m!n*a4F74{2@F3yaL(6?0n6a@%!D-@4tR-!+uRzq1k@*i3<!YnBoMYN)F+6N%Oxe~Gf&zJKN9N)PgJGT62wV1KCYmu<@mmU'
    'oHyDy;QsFBX4c5?Lle(+Jr0G)&diJ_V@~w>js~#QUp*Wk7XbJ}7G<?py<<V4?i1yOQS`JKkH4VB(S887t4Z~X)hAME_+<5QE_M!='
    '_PKjn*8H3;{FCereJv4r_Kp@>?X~<Y5&ZqxJvnfDaJ2ZlzHGJU$+1%-OLJThH18w<7pUeV7fjnR>5tf`?<<H}phWRnf))ZNYTkib'
    'z00AJxW911#Y`%UdXB7|P!o6|3#SmV++;ArO+^wV42gDS*il+Y+c2ah+EZOFLrbR^Ef#tlnW7(=rLVLiV)I$^k;^pcg%{cm<W8|*'
    '6T55ouLHUKDve!1mAukgceA+rH=zoT01g#b<lWD{+*Gelr@!bBOcJs&rn~l_53!-Ru^qtyf>aLLpg=MXX8};Qj$rSdP)hnHUAtDf'
    'p>jGc>ct#<`u|aT@eKhHU|x&qkeC}Tq*DQByLgVvUb%37|0uhl9?K*pAFGhoo5C721SCh|V(vtsXB7T9yZJ4jG|vk_;!?PkIZoS@'
    'p1tYAG2$B{0cw>xMruebGDR$+BsNkEzYAN7-Y2iy>%lw9g!lOK?g8M3q!e40_(P78HQ#?eX<6st;{J1m=eI`_e6(1e;a%{M94b65'
    'p`pv@z*#vj2guLh$$J7d9FNBMS{R{Hj2KW<UC{$Wk*|Y>#jEG5L6GwG;7CX{o%t;3O-+%enPgvgeK*$Z=kvgi;&3~U(-kni&VKm3'
    '8e7%`_>MkQJ&y&0aPDlJxf{Pg-#~kKYq$J;Lmc}<Y>wZ>O9bz3c3(9_ZG^6UPmZ@02;2_eHAHT#G<`zcJa0VxyN*ja_)Nf*+Cec9'
    '(-9owm<FC?O+eF)B;!y9fuuT)+4^&7L>9AeA2dPc85nitLMupmau;fNdz0nY?VB(6cmJcw24y&S<(nrHh~qvMM8?JtTo-F>VHb>?'
    'm#E=DwqL6LA;iKJ)q5?I^P*0;d-w4qrIsj;GVw8}r|rf!s>H1MS`ZxgYAZqvA9_#yJUvV%F;|<K^IPnJVdsn28MN$p4kN9{41MLd'
    '<Cgm}fyJ<^LaAQa?eOO%@t?O>U#oY0rN8LVP7<=Q;k)*r+ifUrjPA(-K)01?3U8V9@cFUzXMl>R^kGmS+0G6?f>ccke7n-yr!Ld6'
    'v35zF35;D6G;BL094lpiY{H6dp95s2>~c=%I{sYTKg#&$QQ9m$a>u#&bjOqSP;^cph^TkArJFB2nZNC|ZO~{>_uKX_RU0&*DD&Dq'
    'j!#v&gB%Jf+a2Qge3iSzzXh?z{W~YAw1jY!iH{9FZ8N?JCgjZLju&9kjjwp2q|P_0#Zh;4h)W3G+%+Tw>aDy!jg&Iq1u<YTv|bd;'
    '>QQt5$Z;ZlVenfGJ8dwLA0=SS&50VjCXI|Za|cSg>_`Tk)5T~VI4e)_kij$^i5R;MjgBz)D8%?RXk?-=e*qf0(o4{asp;Pz-B|o0'
    'LSJ}V01N451m`RkIDy;#!xg}aHSPv$m9OC{cX4!MwBC9+jP@U<W7NlC^bl<QMTB+6r}T9yR+fd-=X`tNuF+VPzD~wUHMP6iY;7l;'
    'KiZGM4=q^53>T^I)8Vw-`uk^L_0El@->o22s&6+$56=9%Y+`n$nreAbf(*h~gwaJ3n69LUz4(;<Y4J7tw-&kj&zL>ZsL{+$zz^U5'
    'x5M`n^j41p`Gp(p<}u)1N$J}Lzz3TwIv<QD98fRa7@l$VQIl|0@ir-3+g+mY&Aw|A@sNe7aQ*b<PI$)ohYdpRk479I%Ykg{?ji<Y'
    '%*9We)aKEE1?VtXx*mep%Rg*Vn^ogZI>_M`L65VK@(JYneI}^w#f$H(B@_(gg^!!m>xsn$Hb%5@_^wgYG30<aa-I;3^X{uA-QRS?'
    '1+Ohf(s3AgIG77xH;S7@?ELh{2E||;zH8JbkGUZJ@rV-A6+dkf^pr*9oRYA;K%xOBUHZ1sSq+8R@Lb>VRu`f8bL)n}b{Dc8$thwj'
    'z~?f9&ndslO0xa!T7>RA-CB`kDgD*)?0mek`)T(F`$=L>im9KRJ`1GVMD?ydhxvTf&0OheXFC#}NZDNc9J-5{NM_8hziG)u^?{4@'
    'pty)^wEN=9->*QdY+onL$6rp=e>xnRLcI`kH(h8hs5#c5-m0?9v+qw$vBx=Fa|FF^Lm4gY$z)`TcJtk3?SN}+E~D0PW7Y+H6WS4L'
    '#V#~r#)Gjj#uQd0;$=ltr}S`XQ(S&gv(=1Rvm1qh!FKb@N8O{5=d-82(YK?G=f>FHu~3W_?L!lxS&yccDb#$<_)_v7P8;%`J#Lpv'
    'Ps|d1X^*}573PXwYB0EM=?yP=2!Ofzqe`JsFKBOYn45J579D~uUqxnM!aob=N&M=Iv`_uIZD&A^Kf+g~Pnru2e>(1SfX`Rw(IwDI'
    '{ky_{6-tky@0SyEwE1f}4+a04cDAS!_WT>n6}`|{@ZkKiXPHOOT<a0}x6u4<;9r5ZqZswUzzk>Zs%>1Uza~`{u?Uk1&Q`!nU&wAM'
    'abvLteKqu0x67qy&@ML<ey+TKX%e}cTsDr&`%nY}*w(-#Y)|;etoJ2wKs|1OdgiP*p60bvbsu4@-TP+3Qy(#)&Qs0tn2(!S@K7wo'
    '()Gon{T%txH~2<{$BhL?Z%r7W=Nl+u^KTR`-Z}mvSi66TZma#LpJBKiv7)VJHznf1XSqp^f`6l}a(Mh%ZZ9I?-(-`~o!E%v8NBvu'
    'c%?7!b-Cq+!cRK(CuX7Zb++i_2hGXP;!rkt=|afh=v(}|z;WYwbOvmZ@b4f5a%s?2I`3F|9lOOCZ4`qi&R6I8><r6$UB{iNRUcxk'
    '_f^d{x{VB95RAJ6i8R`E3kX5Hn$EzgAHb4-4cgC2@w@xu%1^z9ZonxjB9X^y=p1}vrh9iSW+G{7dtn@XgKw`mZY(tU$)snVJYW6C'
    '#$T`a(Z#j1jU4autv>EN&xM^nfzW8-*G?-_hj^ZrV0&wO8H7Kaa8XzYJ`{P5aG_D%iAMi+s7v<5XCD`7_LxKZ*eRgO<~-ByA83|K'
    'GXk_X(FQt8>)C>8ni1=Y?LFL-Vp_yIy<4{{TL%ufSG!&=tB~-_C^n&c$dwp^z>gi*k3e^U%nv2l&U`LEQ8WX^0u^-gra_>MoTZ3`'
    '9|d7{OVV&u3-@Q?izLnod>QWu%}c1x<h^kHWq@KA(huj?5vQe`r+U&Rc)Kv2(2~u%Z*olt3g5_gHqm2{+lEqkCP@!2ty<Fm_;?-o'
    'OLx_T@IDWgamWImd0Iwm^KfVw2-d8<>3YNvn<>V|X*E)vP1J})>$No5_vd-SYZHJS=Vcq)o;1=(j0=id{wtU#)(|i3-4}6SeNv`T'
    ';=KVa@dw%X@8EA86?kU_9B7xyGfBGs21Q`ftIU7nX!YUa`3%ING^6@#jm%KCWAPlLqRvV<=Djc1DD)w*5#c#iL1C>Y<e;}}u~$LZ'
    '3qeb`Whq78CxsfNJ|?Cf#bSd3`Z(;{6=c?6ThwrOgIR=;_F*nyM|W3}QN9BseDU02^5JUIEL`EJKK_{HGkG7A%fB1YKFW$U!BLoN'
    'JQUD;hU2)M7_*=nvmN)rcj3E#H92uu$aJyw-MReR;YM~H%3ELhu)uo~3p+i|V>@yF7^BW1pwmLnW6s+L^(_7F!*Y=7ctN9CqFojP'
    'Z?qoO8A8|WeQVMfpjOYMtlZ_xK2uuxmnQ70^20w&V1K&(`s>~Oeg$8Wd33Dd$bJ;h@*lf8q)!lJKfKdMU)g?WIaoc#n$rHYh5f4v'
    'I`EJ37|`6~T6cT5;kZ4C?)FF8%<Q!+dmD;H8+eDz<|*dw0LN*m-Uv8KAGN_4na3BwV;iWh){*WqJurXqJ_uqN%{iMpISBOh7KP7c'
    'Hv6*m*(P-&d-!U41DyuYTN$f~YbW%AHbjqeqwQo^N)*|&i(SZN?-HhZ+YtLn!#iqpR+EL00bQ8Hb$KoK4@7B5<EseQ+c=%nxEE2}'
    'MkJM=ctvulMqp4lN!v>AH0g-rIFkXBeNyjk3?H1i97ilN4>uX=@oExjRpc{F4KLzSJ>wZ4hL-oClU$eaej~mGbLU|zl~-@Xp#H>#'
    'Z^sgc{SYR}u<og-Dx`vUO=~-$&%d2)IqjQfo+OA6aTmXDmh`1b(o*fD)(Pi37V6^yjIti6SSMw>{_5g7@pq0Nf4<WLe46j#!Htt?'
    'D!@s^U=zE^tsMJkAzzX|6jepGqD|fG^Ztv6w+wr|QI7`de7_$Fo#~+@Q%J{S8l=lGSle`5%f*?3J0a3nFC;Pn`+`gX9riVV?l!;%'
    'VKbhGY!?gZcY<x4hSur2D;(L?z7Ts6IzRG9HBU=aA<kO}O?Wt(QV{;`Nd1!K`a!sMJbb<<<r$)@n$d-)yY*e*NA7Cy<^>w!+Z$5w'
    '^$Sbckc+qL2d8p|rd*yGw1XjuVW2Vyh7G}BN<x#&0GRIhg9%B;e|DbSBq$<M(&OR`8C9*JEEHQZl|3oXR7hZH(EZ&B*W1l?5V^i+'
    'I!-9(<u_q))HXAd27rLsj&!j>Pl!RY8uens)f)L`mG~^H;Dqhq?(=dr6Nk2$G!r0znawd`<JFpH1jNhS3gdyE5bH5RD~tzMWrg>f'
    ')Zf3v;<Mwgw$4i2COaXsr6#?=xb7pn8-ao!^8ZJVF642O{nW!|R|WgwrEpI0wA>0g)FS94kVC}|;!b3uddp@e{@ltIx{jv>KTn=m'
    '=cgXz#P7e$FZyC0|3}d*XGK(iEL1#4_Rd)>#NsFG(i;71ulKK(_0#{8r~AosUPSm)R+<0y|Nit4Z2ctl(tVD%q4>$(ZS!?DuI-Dh'
    'BzZBr`RzY%zTAJh`fPu``X4uU_Qy~Ey#LR;o7uajJ>}Vs(u&MQx}(L*HltV=f>}Gy_9h5CWZ{&Gd7}avp!6K)X+<HRQZa8-K%+|('
    '0WF+O%9lz~mF2xrk*OY2Z!fZk(DCPws8Tu<@kRxsnjr2JCd@&j-^wsyelG5P3xb)BFa#5d$X#q5FS}L*RX`_2y-h*&FDDp++6VQh'
    'A}SQ}Munq#%%r_=R>?~&sFK;2@HWLV!Wo=KuD3;%%C3Mn+E<1sp}<NY3uRZp8x_h3MJQ3Qj5ppk!tE`2A#YSTW1JXm9i@94aHF%l'
    'kT)tEoRLi!#My}mMA7Vvc%y=uq6lWa^<sD9;fkhE$lDao;1VS=^PMmZexQoxP{bP*Ob<mcV*MZ%3)f$v%BEP#8x@a*G7I3uaq|B_'
    '?<uU9i7u4#M#VEgSu*gV7&l7W74SxdGR7HjhREa1@a+ya2UC>!ve3shVA=QIrbvdDD1*!gC!Rm1BS7S3&ZC0fsE}}?vz(npB_!(&'
    '3u%B7qwOAwlZd0agKOtbih84h8lh~FilPO9i1I?-sBk7IrY^ZqPW%<P1R^>q>Wwb4^-%WQcx(GnIJoX8FXN4hW`HA_U}YzZE^Fr*'
    'S3IS1+KQ-uRz!dMDXGv;zW=XYkW~6#Ee=BKO)Z?QQtOTDiN7aJ{r|ik@}8;VvVepqzn2Lu%BA*`<1f0&@YmT4R)pjJ2wjBHItb!N'
    'n^Ka+BL7RE&;oss1^#dozQGFi+3^~&o)-LH!i5&D?|F0r^*!&ugoq%-@1DJIpXlUxDDS^S2`$QbJg1XmR@na!h4{bzFX^_JeE'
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
