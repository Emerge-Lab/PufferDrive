// Microbenchmark of lattice_rail_obs_foot variants on dumped real frames; every variant must match ref bit for bit.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define LATTICE_RAIL_SAMPLES 640
#define LATTICE_RAIL_SPACING_M 0.5f
#define LATTICE_GEOMETRY_EPS 1e-6f
#define RAIL_OBS_COARSE_STRIDE 8
#define RAIL_OBS_MAX_D_CURVATURE 0.8f
#define RAIL_OBS_UNIQUE_MIN_SEPARATION_M 10.0f
#define RAIL_OBS_UNIQUE_D_SEPARATION 1.5f
#define RAIL_OBS_UNIQUE_SLACK_M 4.0f
#define Z_BUFFER 4.0f
#define COARSE_CAP (LATTICE_RAIL_SAMPLES / RAIL_OBS_COARSE_STRIDE + 1)

struct LatticeRail {
    float x[LATTICE_RAIL_SAMPLES];
    float y[LATTICE_RAIL_SAMPLES];
    float heading[LATTICE_RAIL_SAMPLES];
    float curvature[LATTICE_RAIL_SAMPLES];
    float v_env[LATTICE_RAIL_SAMPLES];
    float edge_left_m[LATTICE_RAIL_SAMPLES];
    float edge_right_m[LATTICE_RAIL_SAMPLES];
    int sample_count;
    float s_start_m;
};

typedef struct {
    float x, y, heading, curvature, curvature_rate, v_env, edge_left_m, edge_right_m;
    int sample_idx;
} LatticeRailPoint;

typedef struct {
    float s_m, d_m, cos_heading, sin_heading;
} LatticeRailFoot;

static float clip(float value, float min, float max) { return value < min ? min : (value > max ? max : value); }
static inline float fmaxf_inline(float a, float b) { return a > b || b != b ? a : b; }
static inline float fminf_inline(float a, float b) { return a < b || b != b ? a : b; }
static float lattice_wrap_angle(float angle) {
    while (angle > (float) M_PI) angle -= 2.0f * (float) M_PI;
    while (angle < -(float) M_PI) angle += 2.0f * (float) M_PI;
    return angle;
}

__attribute__((noinline)) static LatticeRailPoint lattice_rail_at(const struct LatticeRail *rail, float s_m) {
    float position = (s_m - rail->s_start_m) / LATTICE_RAIL_SPACING_M;
    int sample_idx = (int) floorf(position);
    sample_idx = sample_idx < 0 ? 0 : (sample_idx > rail->sample_count - 2 ? rail->sample_count - 2 : sample_idx);
    float t = clip(position - sample_idx, 0.0f, 1.0f);
    int next_idx = sample_idx + 1;
    LatticeRailPoint point;
    point.x = rail->x[sample_idx] + t * (rail->x[next_idx] - rail->x[sample_idx]);
    point.y = rail->y[sample_idx] + t * (rail->y[next_idx] - rail->y[sample_idx]);
    point.heading = lattice_wrap_angle(rail->heading[sample_idx] + t * lattice_wrap_angle(rail->heading[next_idx] - rail->heading[sample_idx]));
    point.curvature = rail->curvature[sample_idx] + t * (rail->curvature[next_idx] - rail->curvature[sample_idx]);
    point.curvature_rate = (rail->curvature[next_idx] - rail->curvature[sample_idx]) / LATTICE_RAIL_SPACING_M;
    point.v_env = fminf_inline(rail->v_env[sample_idx], rail->v_env[next_idx]);
    point.edge_left_m = fminf_inline(rail->edge_left_m[sample_idx], rail->edge_left_m[next_idx]);
    point.edge_right_m = fminf_inline(rail->edge_right_m[sample_idx], rail->edge_right_m[next_idx]);
    point.sample_idx = t < 0.5f ? sample_idx : next_idx;
    return point;
}

typedef struct {
    float heading, curvature;
} LatticeRailBend;

// heading and curvature of lattice_rail_at, nothing else
__attribute__((noinline)) static LatticeRailBend lattice_rail_bend_at(const struct LatticeRail *rail, float s_m) {
    float position = (s_m - rail->s_start_m) / LATTICE_RAIL_SPACING_M;
    int sample_idx = (int) floorf(position);
    sample_idx = sample_idx < 0 ? 0 : (sample_idx > rail->sample_count - 2 ? rail->sample_count - 2 : sample_idx);
    float t = clip(position - sample_idx, 0.0f, 1.0f);
    int next_idx = sample_idx + 1;
    LatticeRailBend bend;
    bend.heading = lattice_wrap_angle(rail->heading[sample_idx] + t * lattice_wrap_angle(rail->heading[next_idx] - rail->heading[sample_idx]));
    bend.curvature = rail->curvature[sample_idx] + t * (rail->curvature[next_idx] - rail->curvature[sample_idx]);
    return bend;
}

typedef struct {
    const struct LatticeRail *rail;
    int coarse_count;
    float coarse_x[COARSE_CAP];
    float coarse_y[COARSE_CAP];
    float coarse_s[COARSE_CAP];
    float s_low_m;
    float s_high_m;
    float car_z;
    // annulus variant
    float car_x, car_y;
    float coarse_car_dist[COARSE_CAP]; // sorted ascending
    int coarse_by_car_dist[COARSE_CAP];
} Frame;

static void build_frame(const struct LatticeRail *rail, float car_z, float s_low, float s_high, Frame *frame) {
    frame->rail = rail;
    frame->coarse_count = 0;
    for (int sample_idx = 0; sample_idx < rail->sample_count; sample_idx += RAIL_OBS_COARSE_STRIDE) {
        frame->coarse_x[frame->coarse_count] = rail->x[sample_idx];
        frame->coarse_y[frame->coarse_count] = rail->y[sample_idx];
        frame->coarse_s[frame->coarse_count] = rail->s_start_m + frame->coarse_count * RAIL_OBS_COARSE_STRIDE * LATTICE_RAIL_SPACING_M;
        frame->coarse_count++;
    }
    frame->s_low_m = s_low;
    frame->s_high_m = s_high;
    frame->car_z = car_z;
}

static void build_frame_annulus(const struct LatticeRail *rail, float car_z, float s_low, float s_high, float car_x, float car_y, Frame *frame) {
    build_frame(rail, car_z, s_low, s_high, frame);
    frame->car_x = car_x;
    frame->car_y = car_y;
    for (int coarse_idx = 0; coarse_idx < frame->coarse_count; coarse_idx++) {
        float dx = frame->coarse_x[coarse_idx] - car_x;
        float dy = frame->coarse_y[coarse_idx] - car_y;
        float dist = sqrtf(dx * dx + dy * dy);
        int pos = coarse_idx;
        while (pos > 0 && frame->coarse_car_dist[pos - 1] > dist) {
            frame->coarse_car_dist[pos] = frame->coarse_car_dist[pos - 1];
            frame->coarse_by_car_dist[pos] = frame->coarse_by_car_dist[pos - 1];
            pos--;
        }
        frame->coarse_car_dist[pos] = dist;
        frame->coarse_by_car_dist[pos] = coarse_idx;
    }
}

static float lattice_segment_dist_sq(const struct LatticeRail *rail, int seg_idx, float x, float y) {
    float seg_x = rail->x[seg_idx + 1] - rail->x[seg_idx];
    float seg_y = rail->y[seg_idx + 1] - rail->y[seg_idx];
    float rel_x = x - rail->x[seg_idx];
    float rel_y = y - rail->y[seg_idx];
    float seg_len_sq = seg_x * seg_x + seg_y * seg_y;
    float t = seg_len_sq > 1e-9f ? clip((rel_x * seg_x + rel_y * seg_y) / seg_len_sq, 0.0f, 1.0f) : 0.0f;
    float dx = rel_x - t * seg_x;
    float dy = rel_y - t * seg_y;
    return dx * dx + dy * dy;
}

// shared tail from the nearest coarse index on (identical in every variant except the uniqueness scan)
#define FOOT_FROM_NEAREST(NEAREST_COARSE_IDX, NEAREST_COARSE_DIST_SQ)                                                   \
    int coarse_sample_idx = (NEAREST_COARSE_IDX) * RAIL_OBS_COARSE_STRIDE;                                              \
    int first_idx = coarse_sample_idx - RAIL_OBS_COARSE_STRIDE < 0 ? 0 : coarse_sample_idx - RAIL_OBS_COARSE_STRIDE;  \
    int last_idx = coarse_sample_idx + RAIL_OBS_COARSE_STRIDE > rail->sample_count - 1                                 \
        ? rail->sample_count - 1                                                                                      \
        : coarse_sample_idx + RAIL_OBS_COARSE_STRIDE;                                                                 \
    int nearest_idx = coarse_sample_idx;                                                                              \
    float nearest_dist_sq = (NEAREST_COARSE_DIST_SQ);                                                                 \
    for (int sample_idx = first_idx; sample_idx <= last_idx; sample_idx++) {                                          \
        float dx = rail->x[sample_idx] - x;                                                                           \
        float dy = rail->y[sample_idx] - y;                                                                           \
        float dist_sq = dx * dx + dy * dy;                                                                            \
        nearest_idx = dist_sq < nearest_dist_sq ? sample_idx : nearest_idx;                                           \
        nearest_dist_sq = dist_sq < nearest_dist_sq ? dist_sq : nearest_dist_sq;                                      \
    }                                                                                                                 \
    int seg_idx = nearest_idx < rail->sample_count - 1 ? nearest_idx : nearest_idx - 1;                               \
    if (nearest_idx > 0                                                                                               \
        && lattice_segment_dist_sq(rail, nearest_idx - 1, x, y) < lattice_segment_dist_sq(rail, seg_idx, x, y)) {     \
        seg_idx = nearest_idx - 1;                                                                                    \
    }                                                                                                                 \
    float seg_x = rail->x[seg_idx + 1] - rail->x[seg_idx];                                                            \
    float seg_y = rail->y[seg_idx + 1] - rail->y[seg_idx];                                                            \
    float seg_len = fmaxf_inline(sqrtf(seg_x * seg_x + seg_y * seg_y), LATTICE_GEOMETRY_EPS);                         \
    float rel_x = x - rail->x[seg_idx];                                                                               \
    float rel_y = y - rail->y[seg_idx];                                                                               \
    float foot_s = rail->s_start_m + seg_idx * LATTICE_RAIL_SPACING_M                                                 \
        + (rel_x * seg_x + rel_y * seg_y) / seg_len * LATTICE_RAIL_SPACING_M / seg_len;                               \
    float foot_d = (seg_x * rel_y - seg_y * rel_x) / seg_len;                                                         \
    if (foot_s < frame->s_low_m || foot_s > frame->s_high_m) {                                                        \
        return 0;                                                                                                     \
    }                                                                                                                 \
    LatticeRailPoint point = lattice_rail_at(rail, foot_s);                                                           \
    if (foot_d * point.curvature >= RAIL_OBS_MAX_D_CURVATURE) {                                                       \
        return 0;                                                                                                     \
    }                                                                                                                 \
    float abs_d = fabsf(foot_d);                                                                                      \
    float clear_sq = (abs_d + RAIL_OBS_UNIQUE_SLACK_M) * (abs_d + RAIL_OBS_UNIQUE_SLACK_M);                           \
    float separation_m = fmaxf_inline(                                                                                \
        RAIL_OBS_UNIQUE_MIN_SEPARATION_M,                                                                             \
        RAIL_OBS_UNIQUE_D_SEPARATION * abs_d + RAIL_OBS_UNIQUE_SLACK_M);

#define FOOT_FINISH                                                                                                   \
    float rail_z = frame->car_z;                                                                                      \
    if (fabsf(z - rail_z) > Z_BUFFER) {                                                                               \
        return 0;                                                                                                     \
    }                                                                                                                 \
    foot->s_m = foot_s;                                                                                               \
    foot->d_m = foot_d;                                                                                               \
    foot->cos_heading = cosf(point.heading);                                                                          \
    foot->sin_heading = sinf(point.heading);                                                                          \
    return 1;

// ---- ref: verbatim 6d807a6c (lane z branch removed)
__attribute__((noinline)) static int foot_ref(const Frame *frame, float x, float y, float z, LatticeRailFoot *foot) {
    const struct LatticeRail *rail = frame->rail;
    float coarse_dist_sq[COARSE_CAP];
    int nearest_coarse_idx = 0;
    for (int coarse_idx = 0; coarse_idx < frame->coarse_count; coarse_idx++) {
        float dx = frame->coarse_x[coarse_idx] - x;
        float dy = frame->coarse_y[coarse_idx] - y;
        coarse_dist_sq[coarse_idx] = dx * dx + dy * dy;
        nearest_coarse_idx
            = coarse_dist_sq[coarse_idx] < coarse_dist_sq[nearest_coarse_idx] ? coarse_idx : nearest_coarse_idx;
    }
    FOOT_FROM_NEAREST(nearest_coarse_idx, coarse_dist_sq[nearest_coarse_idx])
    for (int coarse_idx = 0; coarse_idx < frame->coarse_count; coarse_idx++) {
        float sample_s_m = rail->s_start_m + coarse_idx * RAIL_OBS_COARSE_STRIDE * LATTICE_RAIL_SPACING_M;
        if (coarse_dist_sq[coarse_idx] < clear_sq && fabsf(sample_s_m - foot_s) > separation_m) {
            return 0;
        }
    }
    FOOT_FINISH
}

// ---- reg: running minimum in a register
__attribute__((noinline, unused)) static int foot_reg(const Frame *frame, float x, float y, float z, LatticeRailFoot *foot) {
    const struct LatticeRail *rail = frame->rail;
    float coarse_dist_sq[COARSE_CAP];
    int nearest_coarse_idx = 0;
    float nearest_coarse_dist_sq = INFINITY;
    for (int coarse_idx = 0; coarse_idx < frame->coarse_count; coarse_idx++) {
        float dx = frame->coarse_x[coarse_idx] - x;
        float dy = frame->coarse_y[coarse_idx] - y;
        float dist_sq = dx * dx + dy * dy;
        coarse_dist_sq[coarse_idx] = dist_sq;
        nearest_coarse_idx = dist_sq < nearest_coarse_dist_sq ? coarse_idx : nearest_coarse_idx;
        nearest_coarse_dist_sq = dist_sq < nearest_coarse_dist_sq ? dist_sq : nearest_coarse_dist_sq;
    }
    FOOT_FROM_NEAREST(nearest_coarse_idx, nearest_coarse_dist_sq)
    for (int coarse_idx = 0; coarse_idx < frame->coarse_count; coarse_idx++) {
        float sample_s_m = rail->s_start_m + coarse_idx * RAIL_OBS_COARSE_STRIDE * LATTICE_RAIL_SPACING_M;
        if (coarse_dist_sq[coarse_idx] < clear_sq && fabsf(sample_s_m - foot_s) > separation_m) {
            return 0;
        }
    }
    FOOT_FINISH
}

// ---- twopass: distances first (independent iterations), then the first index of the minimum
__attribute__((noinline, unused)) static int foot_twopass(const Frame *frame, float x, float y, float z, LatticeRailFoot *foot) {
    const struct LatticeRail *rail = frame->rail;
    float coarse_dist_sq[COARSE_CAP];
    for (int coarse_idx = 0; coarse_idx < frame->coarse_count; coarse_idx++) {
        float dx = frame->coarse_x[coarse_idx] - x;
        float dy = frame->coarse_y[coarse_idx] - y;
        coarse_dist_sq[coarse_idx] = dx * dx + dy * dy;
    }
    float min_even = coarse_dist_sq[0];
    float min_odd = coarse_dist_sq[0];
    for (int coarse_idx = 1; coarse_idx + 1 < frame->coarse_count; coarse_idx += 2) {
        min_odd = coarse_dist_sq[coarse_idx] < min_odd ? coarse_dist_sq[coarse_idx] : min_odd;
        min_even = coarse_dist_sq[coarse_idx + 1] < min_even ? coarse_dist_sq[coarse_idx + 1] : min_even;
    }
    float min_dist_sq = min_odd < min_even ? min_odd : min_even;
    min_dist_sq = coarse_dist_sq[frame->coarse_count - 1] < min_dist_sq ? coarse_dist_sq[frame->coarse_count - 1] : min_dist_sq;
    int nearest_coarse_idx = 0;
    while (coarse_dist_sq[nearest_coarse_idx] != min_dist_sq) {
        nearest_coarse_idx++;
    }
    FOOT_FROM_NEAREST(nearest_coarse_idx, min_dist_sq)
    for (int coarse_idx = 0; coarse_idx < frame->coarse_count; coarse_idx++) {
        float sample_s_m = rail->s_start_m + coarse_idx * RAIL_OBS_COARSE_STRIDE * LATTICE_RAIL_SPACING_M;
        if (coarse_dist_sq[coarse_idx] < clear_sq && fabsf(sample_s_m - foot_s) > separation_m) {
            return 0;
        }
    }
    FOOT_FINISH
}

// ---- annulus: |q - c_j| >= | |q - car| - |c_j - car| |; only coarse samples whose car distance can compete are read
#define ANNULUS_MARGIN_M 0.05f
__attribute__((noinline, unused)) static int foot_annulus(const Frame *frame, float x, float y, float z, LatticeRailFoot *foot) {
    const struct LatticeRail *rail = frame->rail;
    int count = frame->coarse_count;
    float qx = x - frame->car_x;
    float qy = y - frame->car_y;
    float query_car_dist = sqrtf(qx * qx + qy * qy);
    int low = 0;
    int high = count;
    while (low < high) {
        int mid = (low + high) / 2;
        if (frame->coarse_car_dist[mid] < query_car_dist) {
            low = mid + 1;
        } else {
            high = mid;
        }
    }
    int below = low - 1;
    int above = low;
    int nearest_coarse_idx = -1;
    float nearest_coarse_dist_sq = INFINITY;
    float reach_m = INFINITY;
    for (int visit = 0; visit < count; visit++) {
        float gap_below = below >= 0 ? query_car_dist - frame->coarse_car_dist[below] : INFINITY;
        float gap_above = above < count ? frame->coarse_car_dist[above] - query_car_dist : INFINITY;
        int take_below = gap_below < gap_above;
        float gap = take_below ? gap_below : gap_above;
        if (gap > reach_m) {
            break;
        }
        int coarse_idx = frame->coarse_by_car_dist[take_below ? below : above];
        below -= take_below;
        above += !take_below;
        float dx = frame->coarse_x[coarse_idx] - x;
        float dy = frame->coarse_y[coarse_idx] - y;
        float dist_sq = dx * dx + dy * dy;
        if (dist_sq < nearest_coarse_dist_sq || (dist_sq == nearest_coarse_dist_sq && coarse_idx < nearest_coarse_idx)) {
            nearest_coarse_dist_sq = dist_sq;
            nearest_coarse_idx = coarse_idx;
            reach_m = sqrtf(dist_sq) + ANNULUS_MARGIN_M;
        }
    }
    FOOT_FROM_NEAREST(nearest_coarse_idx, nearest_coarse_dist_sq)
    float clear_reach_m = abs_d + RAIL_OBS_UNIQUE_SLACK_M + ANNULUS_MARGIN_M;
    for (int pos = 0; pos < count; pos++) {
        if (fabsf(frame->coarse_car_dist[pos] - query_car_dist) > clear_reach_m) {
            continue;
        }
        int coarse_idx = frame->coarse_by_car_dist[pos];
        float dx = frame->coarse_x[coarse_idx] - x;
        float dy = frame->coarse_y[coarse_idx] - y;
        float sample_s_m = rail->s_start_m + coarse_idx * RAIL_OBS_COARSE_STRIDE * LATTICE_RAIL_SPACING_M;
        if (dx * dx + dy * dy < clear_sq && fabsf(sample_s_m - foot_s) > separation_m) {
            return 0;
        }
    }
    FOOT_FINISH
}

// ---- annulus2: as annulus, uniqueness over the sorted range found by binary search
__attribute__((noinline, unused)) static int foot_annulus2(const Frame *frame, float x, float y, float z, LatticeRailFoot *foot) {
    const struct LatticeRail *rail = frame->rail;
    int count = frame->coarse_count;
    float qx = x - frame->car_x;
    float qy = y - frame->car_y;
    float query_car_dist = sqrtf(qx * qx + qy * qy);
    int low = 0;
    int high = count;
    while (low < high) {
        int mid = (low + high) / 2;
        if (frame->coarse_car_dist[mid] < query_car_dist) {
            low = mid + 1;
        } else {
            high = mid;
        }
    }
    int split = low;
    int below = split - 1;
    int above = split;
    int nearest_coarse_idx = -1;
    float nearest_coarse_dist_sq = INFINITY;
    float reach_m = INFINITY;
    for (int visit = 0; visit < count; visit++) {
        float gap_below = below >= 0 ? query_car_dist - frame->coarse_car_dist[below] : INFINITY;
        float gap_above = above < count ? frame->coarse_car_dist[above] - query_car_dist : INFINITY;
        int take_below = gap_below < gap_above;
        float gap = take_below ? gap_below : gap_above;
        if (gap > reach_m) {
            break;
        }
        int coarse_idx = frame->coarse_by_car_dist[take_below ? below : above];
        below -= take_below;
        above += !take_below;
        float dx = frame->coarse_x[coarse_idx] - x;
        float dy = frame->coarse_y[coarse_idx] - y;
        float dist_sq = dx * dx + dy * dy;
        if (dist_sq < nearest_coarse_dist_sq || (dist_sq == nearest_coarse_dist_sq && coarse_idx < nearest_coarse_idx)) {
            nearest_coarse_dist_sq = dist_sq;
            nearest_coarse_idx = coarse_idx;
            reach_m = sqrtf(dist_sq) + ANNULUS_MARGIN_M;
        }
    }
    FOOT_FROM_NEAREST(nearest_coarse_idx, nearest_coarse_dist_sq)
    float clear_reach_m = abs_d + RAIL_OBS_UNIQUE_SLACK_M + ANNULUS_MARGIN_M;
    for (int pos = split - 1; pos >= 0 && query_car_dist - frame->coarse_car_dist[pos] <= clear_reach_m; pos--) {
        int coarse_idx = frame->coarse_by_car_dist[pos];
        float dx = frame->coarse_x[coarse_idx] - x;
        float dy = frame->coarse_y[coarse_idx] - y;
        float sample_s_m = rail->s_start_m + coarse_idx * RAIL_OBS_COARSE_STRIDE * LATTICE_RAIL_SPACING_M;
        if (dx * dx + dy * dy < clear_sq && fabsf(sample_s_m - foot_s) > separation_m) {
            return 0;
        }
    }
    for (int pos = split; pos < count && frame->coarse_car_dist[pos] - query_car_dist <= clear_reach_m; pos++) {
        int coarse_idx = frame->coarse_by_car_dist[pos];
        float dx = frame->coarse_x[coarse_idx] - x;
        float dy = frame->coarse_y[coarse_idx] - y;
        float sample_s_m = rail->s_start_m + coarse_idx * RAIL_OBS_COARSE_STRIDE * LATTICE_RAIL_SPACING_M;
        if (dx * dx + dy * dy < clear_sq && fabsf(sample_s_m - foot_s) > separation_m) {
            return 0;
        }
    }
    FOOT_FINISH
}


// ---- uniqmask: uniqueness test without branches over precomputed coarse s
__attribute__((noinline)) static int foot_uniqmask(const Frame *frame, float x, float y, float z, LatticeRailFoot *foot) {
    const struct LatticeRail *rail = frame->rail;
    float coarse_dist_sq[COARSE_CAP];
    int nearest_coarse_idx = 0;
    for (int coarse_idx = 0; coarse_idx < frame->coarse_count; coarse_idx++) {
        float dx = frame->coarse_x[coarse_idx] - x;
        float dy = frame->coarse_y[coarse_idx] - y;
        coarse_dist_sq[coarse_idx] = dx * dx + dy * dy;
        nearest_coarse_idx
            = coarse_dist_sq[coarse_idx] < coarse_dist_sq[nearest_coarse_idx] ? coarse_idx : nearest_coarse_idx;
    }
    FOOT_FROM_NEAREST(nearest_coarse_idx, coarse_dist_sq[nearest_coarse_idx])
    int ambiguous = 0;
    for (int coarse_idx = 0; coarse_idx < frame->coarse_count; coarse_idx++) {
        ambiguous |= (coarse_dist_sq[coarse_idx] < clear_sq) & (fabsf(frame->coarse_s[coarse_idx] - foot_s) > separation_m);
    }
    if (ambiguous) {
        return 0;
    }
    FOOT_FINISH
}

// ---- bend: tail reads heading/curvature only
__attribute__((noinline)) static int foot_bend(const Frame *frame, float x, float y, float z, LatticeRailFoot *foot) {
    const struct LatticeRail *rail = frame->rail;
    float coarse_dist_sq[COARSE_CAP];
    int nearest_coarse_idx = 0;
    for (int coarse_idx = 0; coarse_idx < frame->coarse_count; coarse_idx++) {
        float dx = frame->coarse_x[coarse_idx] - x;
        float dy = frame->coarse_y[coarse_idx] - y;
        coarse_dist_sq[coarse_idx] = dx * dx + dy * dy;
        nearest_coarse_idx
            = coarse_dist_sq[coarse_idx] < coarse_dist_sq[nearest_coarse_idx] ? coarse_idx : nearest_coarse_idx;
    }
    int coarse_sample_idx = nearest_coarse_idx * RAIL_OBS_COARSE_STRIDE;
    int first_idx = coarse_sample_idx - RAIL_OBS_COARSE_STRIDE < 0 ? 0 : coarse_sample_idx - RAIL_OBS_COARSE_STRIDE;
    int last_idx = coarse_sample_idx + RAIL_OBS_COARSE_STRIDE > rail->sample_count - 1 ? rail->sample_count - 1 : coarse_sample_idx + RAIL_OBS_COARSE_STRIDE;
    int nearest_idx = coarse_sample_idx;
    float nearest_dist_sq = coarse_dist_sq[nearest_coarse_idx];
    for (int sample_idx = first_idx; sample_idx <= last_idx; sample_idx++) {
        float dx = rail->x[sample_idx] - x;
        float dy = rail->y[sample_idx] - y;
        float dist_sq = dx * dx + dy * dy;
        if (dist_sq < nearest_dist_sq) {
            nearest_dist_sq = dist_sq;
            nearest_idx = sample_idx;
        }
    }
    int seg_idx = nearest_idx < rail->sample_count - 1 ? nearest_idx : nearest_idx - 1;
    if (nearest_idx > 0 && lattice_segment_dist_sq(rail, nearest_idx - 1, x, y) < lattice_segment_dist_sq(rail, seg_idx, x, y)) {
        seg_idx = nearest_idx - 1;
    }
    float seg_x = rail->x[seg_idx + 1] - rail->x[seg_idx];
    float seg_y = rail->y[seg_idx + 1] - rail->y[seg_idx];
    float seg_len = fmaxf_inline(sqrtf(seg_x * seg_x + seg_y * seg_y), LATTICE_GEOMETRY_EPS);
    float rel_x = x - rail->x[seg_idx];
    float rel_y = y - rail->y[seg_idx];
    float foot_s = rail->s_start_m + seg_idx * LATTICE_RAIL_SPACING_M + (rel_x * seg_x + rel_y * seg_y) / seg_len * LATTICE_RAIL_SPACING_M / seg_len;
    float foot_d = (seg_x * rel_y - seg_y * rel_x) / seg_len;
    if (foot_s < frame->s_low_m || foot_s > frame->s_high_m) {
        return 0;
    }
    LatticeRailBend point = lattice_rail_bend_at(rail, foot_s);
    if (foot_d * point.curvature >= RAIL_OBS_MAX_D_CURVATURE) {
        return 0;
    }
    float abs_d = fabsf(foot_d);
    float clear_sq = (abs_d + RAIL_OBS_UNIQUE_SLACK_M) * (abs_d + RAIL_OBS_UNIQUE_SLACK_M);
    float separation_m = fmaxf_inline(RAIL_OBS_UNIQUE_MIN_SEPARATION_M, RAIL_OBS_UNIQUE_D_SEPARATION * abs_d + RAIL_OBS_UNIQUE_SLACK_M);
    int ambiguous = 0;
    for (int coarse_idx = 0; coarse_idx < frame->coarse_count; coarse_idx++) {
        ambiguous |= (coarse_dist_sq[coarse_idx] < clear_sq) & (fabsf(frame->coarse_s[coarse_idx] - foot_s) > separation_m);
    }
    if (ambiguous) {
        return 0;
    }
    FOOT_FINISH
}

typedef struct {
    struct LatticeRail rail;
    float s_low, s_high, car_z, car_x, car_y;
    int query_count;
    float *queries;
} Record;

typedef struct {
    int ok;
    LatticeRailFoot foot;
} Result;

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

enum { V_REF, V_UNIQMASK, V_BEND, V_REF2, V_COUNT };
static const char *variant_names[V_COUNT] = {"ref", "uniqmask", "bend", "ref_again"};

static long run_variant(int variant, const Record *records, int record_count, Result *results) {
    long out = 0;
    Frame frame;
    for (int r = 0; r < record_count; r++) {
        const Record *rec = &records[r];
        if (0) {
            build_frame_annulus(&rec->rail, rec->car_z, rec->s_low, rec->s_high, rec->car_x, rec->car_y, &frame);
        } else {
            build_frame(&rec->rail, rec->car_z, rec->s_low, rec->s_high, &frame);
        }
        for (int q = 0; q < rec->query_count; q++) {
            float x = rec->queries[3 * q], y = rec->queries[3 * q + 1], z = rec->queries[3 * q + 2];
            Result *res = &results[out++];
            memset(res, 0, sizeof *res);
            switch (variant) {
            case V_REF: res->ok = foot_ref(&frame, x, y, z, &res->foot); break;
            case V_UNIQMASK: res->ok = foot_uniqmask(&frame, x, y, z, &res->foot); break;
            case V_BEND: res->ok = foot_bend(&frame, x, y, z, &res->foot); break;
            case V_REF2: res->ok = foot_ref(&frame, x, y, z, &res->foot); break;
            }
        }
    }
    return out;
}

int main(int argc, char **argv) {
    FILE *file = fopen(argv[1], "rb");
    int repeats = argc > 2 ? atoi(argv[2]) : 5;
    if (file == NULL) {
        return 1;
    }
    int capacity = 8000;
    Record *records = calloc(capacity, sizeof(Record));
    int record_count = 0;
    long query_total = 0;
    long coarse_total = 0;
    while (record_count < capacity) {
        Record *rec = &records[record_count];
        int n;
        if (fread(&n, sizeof n, 1, file) != 1) {
            break;
        }
        rec->rail.sample_count = n;
        if (fread(&rec->rail.s_start_m, sizeof(float), 1, file) != 1 || fread(rec->rail.x, sizeof(float), n, file) != (size_t) n
            || fread(rec->rail.y, sizeof(float), n, file) != (size_t) n || fread(rec->rail.heading, sizeof(float), n, file) != (size_t) n
            || fread(rec->rail.curvature, sizeof(float), n, file) != (size_t) n || fread(&rec->s_low, sizeof(float), 1, file) != 1
            || fread(&rec->s_high, sizeof(float), 1, file) != 1 || fread(&rec->car_z, sizeof(float), 1, file) != 1
            || fread(&rec->car_x, sizeof(float), 1, file) != 1 || fread(&rec->car_y, sizeof(float), 1, file) != 1
            || fread(&rec->query_count, sizeof(int), 1, file) != 1) {
            return 2;
        }
        rec->queries = malloc(sizeof(float) * 3 * (rec->query_count + 1));
        if (fread(rec->queries, sizeof(float), 3 * rec->query_count, file) != (size_t) (3 * rec->query_count)) {
            return 3;
        }
        // the dumped z is the object's own; give the microbench the car's level so the z test passes like most rows
        query_total += rec->query_count;
        coarse_total += (n + RAIL_OBS_COARSE_STRIDE - 1) / RAIL_OBS_COARSE_STRIDE;
        record_count++;
    }
    printf("records %d queries %ld (%.1f per car) coarse %.1f per car\n", record_count, query_total,
           (double) query_total / record_count, (double) coarse_total / record_count);
    Result *reference = calloc(query_total, sizeof(Result));
    Result *results = calloc(query_total, sizeof(Result));
    run_variant(V_REF, records, record_count, reference);
    long ok_count = 0;
    for (long i = 0; i < query_total; i++) {
        ok_count += reference[i].ok;
    }
    printf("ref ok fraction %.3f\n", (double) ok_count / query_total);
    for (int variant = 0; variant < V_COUNT; variant++) {
        double best = 1e30;
        for (int rep = 0; rep < repeats; rep++) {
            double t0 = now_s();
            run_variant(variant, records, record_count, results);
            double elapsed = now_s() - t0;
            best = elapsed < best ? elapsed : best;
        }
        long mismatches = 0;
        for (long i = 0; i < query_total; i++) {
            mismatches += memcmp(&results[i], &reference[i], sizeof(Result)) != 0;
        }
        printf("%-10s %8.2f ns/query  %8.2f us/car  mismatches %ld\n", variant_names[variant], best * 1e9 / query_total,
               best * 1e6 / record_count, mismatches);
    }
    return 0;
}
