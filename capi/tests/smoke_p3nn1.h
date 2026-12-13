/* SPDX-License-Identifier: Apache-2.0
 *
 * smoke_p3nn1.h: THE NEURAL SESSION FROM PLAIN C (lane NN1, 2026-12-07; docs/plans/C_LIBRARY_NN_SURFACE.md 14 row NN1).
 * Included by capi_smoke.c (part `p3nn1`, wired by the wiring lane); uses its CHECK / OK / REFUSED / int64_bits. Every
 * object is made BY NAME (ops.Session) or by a session method (a Program); every method is called with POSITIONAL
 * values (keywords NULL: the schema's order, core/schema/nn_session.json) and its query + 1 in flags. Expectations come
 * from the oracle fixture checks/oracle_fixtures/blocks/Sequential.oracle (torch.nn.Sequential in float64,
 * tools/oracle/gen_blocks.py), from the property Program states (ops.py:3855-3857: a captured program gives the same
 * bits as its operations called one by one) or from the door's source (file:line beside each refusal); never from this
 * library's own output.
 *
 *   predict    case predict_relu (7 x 5 -> linear(8) relu linear(3)): the planted parameters (per Linear its weight
 *              (in, out) row-major, then its bias) uploaded with Session.tensor, Session.linear twice (activation
 *              'relu' on the first), numpy of the result against the fixture at its rtol / atol
 *   capture    the same composition in an inference session captured (inputs [x], outputs [o]) into a Program; its
 *              run on the same X equals numpy(o) BIT FOR BIT; saved and loaded back (Session.load_program), the loaded
 *              program's run equals it bit for bit too
 *   sgd        case sgd_relu (12 x 5 -> linear(8) relu linear(2), SGD, 3 epochs, full batch): a recording session,
 *              the parameters with requires_grad, per epoch mse -> scalar (the epoch's loss, before its step) ->
 *              backward -> step -> reset; the three losses and the 66 parameters after the steps against the fixture
 *   refusals   one per admission group of autograd/session_op_admit.mojo, in the door's words: linear activation
 *              'gelu' (bindings/autograd_ops_frontend_pyapi_door.mojo:1502), mse reduction 'none' (:1661), dropout
 *              p=1.0 (:1643), a session call after close ("this session is closed", :818), layer_norm eps 0 (:1600)
 *
 * One part, serial by nature (its cases share one library load).
 */
#ifndef MOJOLEARN_SMOKE_P3NN1_H
#define MOJOLEARN_SMOKE_P3NN1_H

/* The Session methods' queries (the door's frontend codes, autograd/autograd_ops_frontend_run.mojo) and the
 * Program's (autograd/session_member.mojo SESSION_Q_*). */
enum {
    NN1_Q_CLOSE = 5, NN1_Q_TENSOR = 21, NN1_Q_NUMPY = 24, NN1_Q_SCALAR = 26, NN1_Q_CAPTURE = 27,
    NN1_Q_LOAD_PROGRAM = 28, NN1_Q_RESET = 31, NN1_Q_BACKWARD = 33, NN1_Q_OPTIMIZER = 39, NN1_Q_STEP = 40,
    NN1_Q_LINEAR = 99, NN1_Q_LAYER_NORM = 117, NN1_Q_DROPOUT = 122, NN1_Q_MSE = 125,
    NN1_Q_PROGRAM_RUN = 2000, NN1_Q_PROGRAM_SAVE = 2013,
};

/* ---- the fixture's words (checks/oracle_fixtures/blocks/Sequential.oracle) */

/* case predict_relu: ROWS 7, F 5, H 8, O 3 (lines 10-18) */
static const uint32_t NN1_P_X[35] = {
    3207388706u, 1050658046u, 1056121001u, 1050617394u, 1069075818u, 3211172222u, 3189623306u, 1022671362u,
    3215307013u, 3217082215u, 3219721260u, 3218086744u, 1045338683u, 3208896211u, 3219708799u, 1062052232u,
    3196961244u, 3200390521u, 3204496562u, 3204842778u, 3215467007u, 3208682535u, 3202481964u, 3216947032u,
    3205418097u, 1071211467u, 3211272806u, 3199321603u, 3210640394u, 3200669685u, 3216648622u, 3205801971u,
    3205531456u, 1065452174u, 1063706088u,
};
static const uint32_t NN1_P_W[75] = {
    1059799748u, 1032886119u, 3185524694u, 1028555893u, 1054529244u, 1045525536u, 3198561406u, 1042430840u,
    3209664055u, 3191531289u, 1042172222u, 3196461562u, 3189759185u, 3135544351u, 3204359937u, 3208760946u,
    3182761893u, 3205915903u, 3201967620u, 1043427319u, 1062080287u, 1039095344u, 1029220066u, 1058502234u,
    1057708314u, 1047747597u, 3195225182u, 1056914926u, 3206389344u, 1045146361u, 1047857426u, 1056560514u,
    3203080556u, 1035360514u, 1058273117u, 3180972330u, 1057683422u, 1026452298u, 1050884305u, 1054521953u,
    3163866671u, 3170370365u, 1040537465u, 1007854135u, 3181343166u, 3171839851u, 3184474527u, 1039190699u,
    3187974720u, 1060230471u, 1059630631u, 3193085328u, 1030836948u, 3196647429u, 3204102054u, 1051483894u,
    3191806627u, 3146051419u, 1042482664u, 1041851465u, 3187960197u, 1050450068u, 3203734816u, 1045755535u,
    1025969724u, 3156163076u, 1042404549u, 1047118843u, 3206463593u, 3193011157u, 3204425230u, 1028018005u,
    3179442662u, 3187999767u, 1041014545u,
};
/* rtol, atol, then the 21 predictions (float64 bits) */
static const int64_t NN1_P_TOL[2] = {4532020583610935537LL, 4522084483640850652LL};
static const int64_t NN1_P_WANT[21] = {
    -4619632421346136711LL, 4583066985834452240LL, -4620129123933406962LL, -4634117993738010624LL,
    -4629523932972580864LL, 4594115694303379456LL, -4636517891441742823LL, 4599748000940304414LL,
    4594159782425298011LL, -4627312884468810112LL, 4600942430059642358LL, 4603380354441871590LL,
    -4626069192568435137LL, 4584092249576237520LL, -4641715945888209080LL, -4621383478765783739LL,
    4607662481104272930LL, 4604829913242281220LL, -4620315416752261569LL, 4586908914762351528LL,
    -4618195375939236477LL,
};

/* case sgd_relu: ROWS 12, F 5, H 8, O 2, OPT 0 (sgd), EPOCHS 3, LR (float64 bits) (lines 47-64) */
static const int64_t NN1_S_LR = 4587366580439587226LL;
static const uint32_t NN1_S_X[60] = {
    1069177261u, 1057257876u, 3219256790u, 1066802056u, 3191238985u, 1049002980u, 1061350061u, 3188860052u,
    3183367741u, 1062016111u, 3199576615u, 1044540635u, 3182548202u, 1055790216u, 3201217698u, 3215612290u,
    3202618899u, 3207378293u, 3216985475u, 3190552819u, 3196253674u, 1065531463u, 3215983050u, 1070197363u,
    1065109112u, 3208383833u, 3208546262u, 3223225892u, 1036509550u, 1068034533u, 1061193177u, 3193339653u,
    1032380746u, 3218398897u, 3215645589u, 1059953430u, 3204914911u, 3196979441u, 1075660361u, 1064136565u,
    3200262197u, 3206821108u, 1051256313u, 3206310752u, 3205908606u, 3216762048u, 3205257938u, 3203551643u,
    1072413158u, 1062093158u, 1044994757u, 3181025259u, 3202939745u, 3218753148u, 3200656740u, 1074472190u,
    3187949487u, 1065503188u, 3199566036u, 3206190852u,
};
static const uint32_t NN1_S_W[66] = {
    3164148575u, 1046612829u, 3189489262u, 3201996115u, 1039762010u, 3194042960u, 3196831012u, 1069072091u,
    3190053623u, 3191582452u, 1052895970u, 1051291245u, 1036209580u, 3214070244u, 3192393369u, 1043647558u,
    3182449773u, 1060484212u, 3212960644u, 3157521181u, 1054117515u, 3188121568u, 3208741945u, 1042420244u,
    1047252229u, 3192208932u, 1023851944u, 1064374190u, 3208547170u, 1066711760u, 1038310933u, 3197708394u,
    3200581208u, 3199929117u, 1055738361u, 1045005783u, 3203873093u, 1040206104u, 3193416329u, 1052910829u,
    3171135211u, 3188733849u, 3188923017u, 3157989165u, 1040498277u, 3174494583u, 3183722785u, 1037560238u,
    3194656146u, 3168506295u, 1057658265u, 1000676794u, 3191411558u, 1009245345u, 3205095880u, 1046487476u,
    1036166573u, 3190211012u, 3189367544u, 3196103635u, 3210037964u, 1052734091u, 3203132407u, 3193382652u,
    1025122969u, 1017578723u,
};
static const uint32_t NN1_S_Y[24] = {
    1047752301u, 3205538218u, 3221016251u, 1052424525u, 1068802513u, 1068421017u, 1055374947u, 1071265238u,
    1062131977u, 1040329689u, 984781121u, 3207559849u, 3198624489u, 1070685122u, 1050833697u, 3217615341u,
    3210732817u, 1067669799u, 1045660941u, 1061196505u, 1060043699u, 1063296047u, 1043234214u, 1053495385u,
};
/* the parameters after the three steps: rtol, atol, then 66 values; the three epoch losses: rtol, atol, 3 values */
static const int64_t NN1_S_W_TOL[2] = {4532020583610935537LL, 4558682469865721177LL};
static const int64_t NN1_S_W_WANT[66] = {
    -4640861529149931700LL, 4597526211656359531LL, -4628853816892964789LL, -4622095337192041463LL,
    4593286734070032754LL, -4626616912013964011LL, -4625011530398935281LL, 4609037891237912550LL,
    -4628412889090216023LL, -4627780101936892249LL, 4600531680152845778LL, 4599741425369196855LL,
    4591808420473009518LL, -4615519781898605435LL, -4626892726649566129LL, 4595740294892382905LL,
    -4633386618825733204LL, 4604558609794754839LL, -4616233949804246347LL, 4589750840220590428LL,
    4601126543867238887LL, -4629463627504133559LL, -4619636362750717896LL, 4595380573551477751LL,
    4596317901737526505LL, -4627238578775204058LL, 4580202791263861504LL, 4605835537160342892LL,
    -4618598168477558257LL, 4607872922102176767LL, -4652233591343652970LL, -4624106410347145650LL,
    -4622636707108189091LL, -4623200804697034167LL, 4601857264066055214LL, 4594897280390377231LL,
    -4621150258926307235LL, 4593710956880891235LL, -4624746091169627307LL, 4600674055013083405LL,
    -4635989879715837431LL, -4629077942173706770LL, -4628483338374607861LL, -4633652747707464426LL,
    4593274496610639187LL, -4635606103926669812LL, -4626844814892738226LL, 4590606680957254554LL,
    -4626626569110426973LL, -4641719617437498595LL, 4603025384066881638LL, 4588142930439051753LL,
    -4653746086283447032LL, -4640451786448592733LL, -4623212520991743840LL, 4596842922444265887LL,
    4591824081368196876LL, -4637053253940510834LL, 4590245924952636689LL, -4624612622629620931LL,
    -4618581543986577141LL, 4600331255412904190LL, -4622362596573246831LL, -4629131485339582093LL,
    4595087073340415327LL, 4592205614888021746LL,
};
static const int64_t NN1_S_L_TOL[2] = {4532020583610935537LL, 4502148214488346440LL};
static const int64_t NN1_S_L_WANT[3] = {4613048367958836165LL, 4610184158936118059LL, 4608445322919401212LL};

/* ---- helpers */

static float nn1_f32(uint32_t bits) {
    float f;
    memcpy(&f, &bits, sizeof f);
    return f;
}

static int nn1_close(double got, double want, double rtol, double atol) {
    double d = got - want;
    if (d < 0) d = -d;
    double s = want < 0 ? -want : want;
    return d <= atol + rtol * s;
}

/* one session method: positional values (keywords NULL), an optional array block, an optional dst block, the
 * method's query + 1 in flags; *value a scalar output, *result a RESULT handle (may be NULL) */
static int64_t nn1_call(int64_t family, int64_t state, int64_t q, int64_t n, const int64_t *kinds, const double *numbers,
                        const int64_t *integers, const char *const *texts, const int64_t *const *handles,
                        int64_t n_arrays, const void *const *arrays, const int64_t *ranks,
                        const int64_t *const *shapes, const int64_t *array_dtypes, int64_t n_dst, void *const *dsts,
                        const int64_t *dst_ranks, const int64_t *const *dst_shapes, const int64_t *dst_dtypes,
                        double *value, int64_t *result) {
    return mojolearn_member_call_named(family, state, MOJOLEARN_OP_PREDICT, NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, 0,
                                       MOJOLEARN_DTYPE_F32, NULL, 0, MOJOLEARN_DTYPE_F32, n, NULL, kinds, numbers,
                                       integers, texts, NULL, handles, n_arrays, NULL, arrays, ranks, shapes,
                                       array_dtypes, n_dst, dsts, dst_ranks, dst_shapes, dst_dtypes, q + 1, value,
                                       result);
}

static int64_t nn1_session(int record, int64_t *family, int64_t *state) {
    const char *keys[1] = {"record"};
    int64_t kinds[1] = {MOJOLEARN_VALUE_BOOL};
    double numbers[1] = {record ? 1.0 : 0.0};
    int64_t integers[1] = {record ? 1 : 0};
    return mojolearn_estimator_new_named("Session", 1, keys, kinds, numbers, integers, NULL, NULL, family, state);
}

/* Session.tensor(x, requires_grad): a float32 rows x cols array -> its id */
static int64_t nn1_tensor(int64_t family, int64_t state, const float *x, int64_t rows, int64_t cols, int grad) {
    int64_t kinds[1] = {MOJOLEARN_VALUE_BOOL};
    double numbers[1] = {grad ? 1.0 : 0.0};
    int64_t integers[1] = {grad ? 1 : 0};
    const void *arrays[1] = {x};
    int64_t ranks[1] = {2};
    int64_t extents[2] = {rows, cols};
    const int64_t *shapes[1] = {extents};
    int64_t dtypes[1] = {MOJOLEARN_DTYPE_F32};
    int64_t id = 0;
    void *dsts[1] = {&id};
    int64_t dst_ranks[1] = {0};
    int64_t dst_dtypes[1] = {MOJOLEARN_DTYPE_I64};
    OK(nn1_call(family, state, NN1_Q_TENSOR, 1, kinds, numbers, integers, NULL, NULL, 1, arrays, ranks, shapes, dtypes,
                1, dsts, dst_ranks, NULL, dst_dtypes, NULL, NULL));
    return id;
}

/* Session.linear(x, weight, bias, activation): the new id (activation NULL: None) */
static int64_t nn1_linear(int64_t family, int64_t state, int64_t x, int64_t w, int64_t b, const char *activation) {
    int64_t kinds[4] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT,
                        activation ? MOJOLEARN_VALUE_TEXT : MOJOLEARN_VALUE_NONE};
    double numbers[4] = {(double)x, (double)w, (double)b, 0.0};
    int64_t integers[4] = {x, w, b, 0};
    const char *texts[4] = {NULL, NULL, NULL, activation};
    int64_t id = 0;
    void *dsts[1] = {&id};
    int64_t dst_ranks[1] = {0};
    int64_t dst_dtypes[1] = {MOJOLEARN_DTYPE_I64};
    OK(nn1_call(family, state, NN1_Q_LINEAR, 4, kinds, numbers, integers, texts, NULL, 0, NULL, NULL, NULL, NULL, 1,
                dsts, dst_ranks, NULL, dst_dtypes, NULL, NULL));
    return id;
}

/* Session.numpy(h) into a float32 dst of `count` elements */
static void nn1_numpy(int64_t family, int64_t state, int64_t h, float *dst, int64_t count) {
    int64_t kinds[1] = {MOJOLEARN_VALUE_INT};
    double numbers[1] = {(double)h};
    int64_t integers[1] = {h};
    void *dsts[1] = {dst};
    int64_t dst_ranks[1] = {1};
    int64_t extent[1] = {count};
    const int64_t *dst_shapes[1] = {extent};
    int64_t dst_dtypes[1] = {MOJOLEARN_DTYPE_F32};
    OK(nn1_call(family, state, NN1_Q_NUMPY, 1, kinds, numbers, integers, NULL, NULL, 0, NULL, NULL, NULL, NULL, 1, dsts,
                dst_ranks, dst_shapes, dst_dtypes, NULL, NULL));
}

/* the planted parameters of linear(H) relu linear(O) on F inputs: W1 (F, H), b1 (1, H), W2 (H, O), b2 (1, O) */
static void nn1_params(int64_t family, int64_t state, const uint32_t *bits, int f, int h, int o, int grad, float *hold,
                       int64_t ids[4]) {
    int n = f * h + h + h * o + o;
    for (int i = 0; i < n; i++) hold[i] = nn1_f32(bits[i]);
    ids[0] = nn1_tensor(family, state, hold, f, h, grad);
    ids[1] = nn1_tensor(family, state, hold + f * h, 1, h, grad);
    ids[2] = nn1_tensor(family, state, hold + f * h + h, h, o, grad);
    ids[3] = nn1_tensor(family, state, hold + f * h + h + h * o, 1, o, grad);
}

/* ---- predict, capture, run, save / load */

static void nn1_predict_case(void) {
    int64_t family = 0, state = 0;
    OK(nn1_session(0, &family, &state));
    if (state == 0) return;
    static float x[35], params[75], got[21], ran[21], loaded_ran[21];
    for (int i = 0; i < 35; i++) x[i] = nn1_f32(NN1_P_X[i]);
    int64_t p[4];
    int64_t xid = nn1_tensor(family, state, x, 7, 5, 0);
    nn1_params(family, state, NN1_P_W, 5, 8, 3, 0, params, p);
    int64_t hid = nn1_linear(family, state, xid, p[0], p[1], "relu");
    int64_t oid = nn1_linear(family, state, hid, p[2], p[3], NULL);
    nn1_numpy(family, state, oid, got, 21);
    double rtol = int64_bits(NN1_P_TOL[0]), atol = int64_bits(NN1_P_TOL[1]);
    for (int i = 0; i < 21; i++)
        CHECK(nn1_close(got[i], int64_bits(NN1_P_WANT[i]), rtol, atol), "nn1 predict_relu[%d]: %.9g against %.9g", i,
              (double)got[i], int64_bits(NN1_P_WANT[i]));
    /* capture([x], [o]) -> a Program (dst 0: its family and handle) */
    int64_t kinds[2] = {MOJOLEARN_VALUE_TENSORS, MOJOLEARN_VALUE_TENSORS};
    double numbers[2] = {1.0, 1.0};
    int64_t counts[2] = {1, 1};
    const int64_t *lists[2] = {&xid, &oid};
    int64_t made[2] = {0, 0};
    void *dsts[1] = {made};
    int64_t dst_ranks[1] = {1};
    int64_t two[1] = {2};
    const int64_t *dst_shapes[1] = {two};
    int64_t dst_dtypes[1] = {MOJOLEARN_DTYPE_I64};
    OK(nn1_call(family, state, NN1_Q_CAPTURE, 2, kinds, numbers, counts, NULL, lists, 0, NULL, NULL, NULL, NULL, 1, dsts,
                dst_ranks, dst_shapes, dst_dtypes, NULL, NULL));
    CHECK(made[0] == family && made[1] != 0, "nn1 capture: the Program state is (%lld, %lld)", (long long)made[0],
          (long long)made[1]);
    /* Program.run(X): the same bits as the operations called one by one (ops.py:3855-3857) */
    const void *arrays[1] = {x};
    int64_t ranks[1] = {2};
    int64_t extents[2] = {7, 5};
    const int64_t *shapes[1] = {extents};
    int64_t dtypes[1] = {MOJOLEARN_DTYPE_F32};
    void *outs[1] = {ran};
    int64_t out_ranks[1] = {2};
    int64_t out_extents[2] = {7, 3};
    const int64_t *out_shapes[1] = {out_extents};
    int64_t out_dtypes[1] = {MOJOLEARN_DTYPE_F32};
    if (made[1] != 0) {
        OK(nn1_call(made[0], made[1], NN1_Q_PROGRAM_RUN, 0, NULL, NULL, NULL, NULL, NULL, 1, arrays, ranks, shapes,
                    dtypes, 1, outs, out_ranks, out_shapes, out_dtypes, NULL, NULL));
        CHECK(memcmp(ran, got, sizeof ran) == 0, "nn1 Program.run differs from the operations called one by one");
        /* save -> Session.load_program -> run: the same bits */
        const char *path = "nn1_smoke_program.mlckpt";
        int64_t skinds[2] = {MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_BOOL};
        double snumbers[2] = {0.0, 1.0};
        int64_t sintegers[2] = {0, 1};
        const char *stexts[2] = {path, NULL};
        OK(nn1_call(made[0], made[1], NN1_Q_PROGRAM_SAVE, 2, skinds, snumbers, sintegers, stexts, NULL, 0, NULL, NULL,
                    NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL, NULL));
        int64_t lkinds[1] = {MOJOLEARN_VALUE_TEXT};
        double lnumbers[1] = {0.0};
        int64_t lintegers[1] = {0};
        const char *ltexts[1] = {path};
        int64_t loaded[2] = {0, 0};
        void *ldsts[1] = {loaded};
        OK(nn1_call(family, state, NN1_Q_LOAD_PROGRAM, 1, lkinds, lnumbers, lintegers, ltexts, NULL, 0, NULL, NULL, NULL,
                    NULL, 1, ldsts, dst_ranks, dst_shapes, dst_dtypes, NULL, NULL));
        if (loaded[1] != 0) {
            void *louts[1] = {loaded_ran};
            OK(nn1_call(loaded[0], loaded[1], NN1_Q_PROGRAM_RUN, 0, NULL, NULL, NULL, NULL, NULL, 1, arrays, ranks,
                        shapes, dtypes, 1, louts, out_ranks, out_shapes, out_dtypes, NULL, NULL));
            CHECK(memcmp(loaded_ran, got, sizeof got) == 0, "nn1 a loaded Program's run differs from the saved one's");
            OK(mojolearn_member_free(loaded[0], loaded[1]));
        }
        remove(path);
        {
            char sidecar[256];
            snprintf(sidecar, sizeof sidecar, "%s.verify.json", path);
            remove(sidecar);
        }
        OK(mojolearn_member_free(made[0], made[1]));
    }
    OK(mojolearn_member_free(family, state));
}

/* ---- SGD steps */

static void nn1_sgd_case(void) {
    int64_t family = 0, state = 0;
    OK(nn1_session(1, &family, &state));
    if (state == 0) return;
    static float x[60], y[24], params[66], after[66];
    for (int i = 0; i < 60; i++) x[i] = nn1_f32(NN1_S_X[i]);
    for (int i = 0; i < 24; i++) y[i] = nn1_f32(NN1_S_Y[i]);
    int64_t p[4];
    int64_t xid = nn1_tensor(family, state, x, 12, 5, 0);
    int64_t yid = nn1_tensor(family, state, y, 12, 2, 0);
    nn1_params(family, state, NN1_S_W, 5, 8, 2, 1, params, p);
    /* optimizer('sgd', lr): the other sixteen values are their defaults */
    int64_t okinds[2] = {MOJOLEARN_VALUE_TEXT, MOJOLEARN_VALUE_FLOAT};
    double onumbers[2] = {0.0, int64_bits(NN1_S_LR)};
    int64_t ointegers[2] = {0, 0};
    const char *otexts[2] = {"sgd", NULL};
    int64_t opt = 0;
    void *odsts[1] = {&opt};
    int64_t scalar_rank[1] = {0};
    int64_t i64[1] = {MOJOLEARN_DTYPE_I64};
    OK(nn1_call(family, state, NN1_Q_OPTIMIZER, 2, okinds, onumbers, ointegers, otexts, NULL, 0, NULL, NULL, NULL, NULL,
                1, odsts, scalar_rank, NULL, i64, NULL, NULL));
    /* lane nn1b: THE TOLERANCES ARE THE SESSION OPS' OWN (not the fixture's, which were set for Sequential's fused
     * trainer). The fixture is float64 (torch); the session computes in float32 with these accumulations per value:
     * a prediction is two dot products (F then H terms) and two bias adds, so its relative error is at most
     * (F + H + 2) * eps with eps = 2^-24 (round to nearest, float32 units); the mse squares it (twice the relative
     * error) and sums ROWS * O squared errors (ROWS * O more roundings) and divides once. Epoch e's loss reads the
     * parameters e steps moved, each step's error carried forward, so its bound grows with e + 1. A safety factor of
     * 8 covers the worst-case-free (random-walk) growth not being assumed. */
    const double nn1_eps = 1.0 / 16777216.0;
    const int nn1_f = 5, nn1_h = 8, nn1_o = 2, nn1_rows = 12;
    double ltol_a = 0.0;
    for (int epoch = 0; epoch < 3; epoch++) {
        double ltol_r = 8.0 * (epoch + 1) * (2.0 * (nn1_f + nn1_h + 2) + nn1_rows * nn1_o + 2) * nn1_eps;
        int64_t hid = nn1_linear(family, state, xid, p[0], p[1], "relu");
        int64_t oid = nn1_linear(family, state, hid, p[2], p[3], NULL);
        /* mse(prediction, target): reduction and weight their defaults */
        int64_t mkinds[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
        double mnumbers[2] = {(double)oid, (double)yid};
        int64_t mintegers[2] = {oid, yid};
        int64_t loss = 0;
        void *mdsts[1] = {&loss};
        OK(nn1_call(family, state, NN1_Q_MSE, 2, mkinds, mnumbers, mintegers, NULL, NULL, 0, NULL, NULL, NULL, NULL, 1,
                    mdsts, scalar_rank, NULL, i64, NULL, NULL));
        double value = 0.0;
        int64_t one_kind[1] = {MOJOLEARN_VALUE_INT};
        double one_number[1] = {(double)loss};
        int64_t one_integer[1] = {loss};
        OK(nn1_call(family, state, NN1_Q_SCALAR, 1, one_kind, one_number, one_integer, NULL, NULL, 0, NULL, NULL, NULL,
                    NULL, 0, NULL, NULL, NULL, NULL, &value, NULL));
        CHECK(nn1_close(value, int64_bits(NN1_S_L_WANT[epoch]), ltol_r, ltol_a), "nn1 sgd epoch %d loss %.9g against %.9g",
              epoch, value, int64_bits(NN1_S_L_WANT[epoch]));
        OK(nn1_call(family, state, NN1_Q_BACKWARD, 1, one_kind, one_number, one_integer, NULL, NULL, 0, NULL, NULL, NULL,
                    NULL, 0, NULL, NULL, NULL, NULL, NULL, NULL));
        int64_t skinds[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_TENSORS};
        double snumbers[2] = {(double)opt, 4.0};
        int64_t sintegers[2] = {opt, 4};
        const int64_t *slists[2] = {NULL, p};
        OK(nn1_call(family, state, NN1_Q_STEP, 2, skinds, snumbers, sintegers, NULL, slists, 0, NULL, NULL, NULL, NULL, 0,
                    NULL, NULL, NULL, NULL, NULL, NULL));
        OK(nn1_call(family, state, NN1_Q_RESET, 0, NULL, NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL, 0, NULL, NULL,
                    NULL, NULL, NULL, NULL));
    }
    nn1_numpy(family, state, p[0], after, 40);
    nn1_numpy(family, state, p[1], after + 40, 8);
    nn1_numpy(family, state, p[2], after + 48, 16);
    nn1_numpy(family, state, p[3], after + 64, 2);
    /* lane nn1b: a parameter after the steps is its start (exact float32) minus lr times the summed gradients; the
     * session's gradient of one weight sums ROWS products through the backward of mse, the second linear and relu
     * (ROWS + H + O + 2 roundings), and each step's update rounds twice, so the error is at most that many eps of
     * the MOVE (|want - start|) per step, times the EPOCHS, plus the final value's own rounding. The factor 64 covers
     * cancellation inside a gradient's sum (its bound is on the sum of magnitudes, which the move underestimates); the
     * floor 64 * eps * max|want| keeps a parameter that barely moved from asking for exact bits. */
    double max_want = 0.0;
    for (int i = 0; i < 66; i++) {
        double w = int64_bits(NN1_S_W_WANT[i]);
        if (w < 0) w = -w;
        if (w > max_want) max_want = w;
    }
    for (int i = 0; i < 66; i++) {
        double want = int64_bits(NN1_S_W_WANT[i]);
        double move = want - (double)nn1_f32(NN1_S_W[i]);
        if (move < 0) move = -move;
        double wtol_a = 64.0 * 3 * (nn1_rows + nn1_h + nn1_o + 2 + 2) * nn1_eps * move + 64.0 * nn1_eps * max_want;
        CHECK(nn1_close(after[i], want, 2.0 * nn1_eps, wtol_a), "nn1 sgd parameter[%d]: %.9g against %.9g",
              i, (double)after[i], want);
    }
    (void)NN1_S_W_TOL;
    (void)NN1_S_L_TOL;
    OK(mojolearn_member_free(family, state));
}

/* ---- one refusal per admission group, in the door's words */

static void nn1_refusal_case(void) {
    int64_t family = 0, state = 0;
    OK(nn1_session(0, &family, &state));
    if (state == 0) return;
    float one[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    int64_t x = nn1_tensor(family, state, one, 2, 2, 0);
    int64_t id = 0;
    void *dsts[1] = {&id};
    int64_t scalar_rank[1] = {0};
    int64_t i64[1] = {MOJOLEARN_DTYPE_I64};
    /* linear(x, x, None, 'gelu'): ops door:1502 */
    {
        int64_t kinds[4] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_NONE, MOJOLEARN_VALUE_TEXT};
        double numbers[4] = {(double)x, (double)x, 0.0, 0.0};
        int64_t integers[4] = {x, x, 0, 0};
        const char *texts[4] = {NULL, NULL, NULL, "gelu"};
        REFUSED(nn1_call(family, state, NN1_Q_LINEAR, 4, kinds, numbers, integers, texts, NULL, 0, NULL, NULL, NULL,
                         NULL, 1, dsts, scalar_rank, NULL, i64, NULL, NULL),
                "ValueError: activation must be None, 'relu', 'sigmoid', 'tanh' or 'softmax'");
        CHECK(strstr(last_error(), "activation must be None") != NULL, "nn1 linear activation refusal: %s", last_error());
    }
    /* mse(x, x, 'none'): ops door:1661 */
    {
        int64_t kinds[3] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_TEXT};
        double numbers[3] = {(double)x, (double)x, 0.0};
        int64_t integers[3] = {x, x, 0};
        const char *texts[3] = {NULL, NULL, "none"};
        REFUSED(nn1_call(family, state, NN1_Q_MSE, 3, kinds, numbers, integers, texts, NULL, 0, NULL, NULL, NULL, NULL,
                         1, dsts, scalar_rank, NULL, i64, NULL, NULL),
                "ValueError: reduction must be 'mean' or 'sum'");
        CHECK(strstr(last_error(), "reduction must be 'mean' or 'sum'") != NULL, "nn1 mse refusal: %s", last_error());
    }
    /* dropout(x, 1.0): ops door:1643 */
    {
        int64_t kinds[2] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_FLOAT};
        double numbers[2] = {(double)x, 1.0};
        int64_t integers[2] = {x, 0};
        REFUSED(nn1_call(family, state, NN1_Q_DROPOUT, 2, kinds, numbers, integers, NULL, NULL, 0, NULL, NULL, NULL,
                         NULL, 1, dsts, scalar_rank, NULL, i64, NULL, NULL),
                "ValueError: p must be in [0, 1)");
        CHECK(strstr(last_error(), "p must be in [0, 1)") != NULL, "nn1 dropout refusal: %s", last_error());
    }
    /* layer_norm(x, x, x, 0.0): ops door:1600 */
    {
        int64_t kinds[4] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_FLOAT};
        double numbers[4] = {(double)x, (double)x, (double)x, 0.0};
        int64_t integers[4] = {x, x, x, 0};
        REFUSED(nn1_call(family, state, NN1_Q_LAYER_NORM, 4, kinds, numbers, integers, NULL, NULL, 0, NULL, NULL, NULL,
                         NULL, 1, dsts, scalar_rank, NULL, i64, NULL, NULL),
                "ValueError: eps must be positive");
        CHECK(strstr(last_error(), "eps must be positive") != NULL, "nn1 layer_norm refusal: %s", last_error());
    }
    /* close, then any operation: ops door:818 */
    OK(nn1_call(family, state, NN1_Q_CLOSE, 0, NULL, NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL, 0, NULL, NULL,
                NULL, NULL, NULL, NULL));
    {
        int64_t kinds[1] = {MOJOLEARN_VALUE_INT};
        double numbers[1] = {(double)x};
        int64_t integers[1] = {x};
        double value = 0.0;
        REFUSED(nn1_call(family, state, NN1_Q_SCALAR, 1, kinds, numbers, integers, NULL, NULL, 0, NULL, NULL, NULL, NULL,
                         0, NULL, NULL, NULL, NULL, &value, NULL),
                "ValueError: this session is closed");
        CHECK(strstr(last_error(), "this session is closed") != NULL, "nn1 closed refusal: %s", last_error());
    }
    OK(mojolearn_member_free(family, state));
}

static void smoke_p3nn1(void) {
    nn1_predict_case();
    nn1_sgd_case();
    nn1_refusal_case();
}

#endif /* MOJOLEARN_SMOKE_P3NN1_H */
