#include "drive.h"
#define Env Drive
#define MY_SHARED
#define MY_PUT
#include "../env_binding.h"

static int my_put(Env *env, PyObject *args, PyObject *kwargs) {
    PyObject *obs = PyDict_GetItemString(kwargs, "observations");
    if (!PyObject_TypeCheck(obs, &PyArray_Type)) {
        PyErr_SetString(PyExc_TypeError, "Observations must be a NumPy array");
        return 1;
    }
    PyArrayObject *observations = (PyArrayObject *)obs;
    if (!PyArray_ISCONTIGUOUS(observations)) {
        PyErr_SetString(PyExc_ValueError, "Observations must be contiguous");
        return 1;
    }
    env->observations = PyArray_DATA(observations);

    PyObject *act = PyDict_GetItemString(kwargs, "actions");
    if (!PyObject_TypeCheck(act, &PyArray_Type)) {
        PyErr_SetString(PyExc_TypeError, "Actions must be a NumPy array");
        return 1;
    }
    PyArrayObject *actions = (PyArrayObject *)act;
    if (!PyArray_ISCONTIGUOUS(actions)) {
        PyErr_SetString(PyExc_ValueError, "Actions must be contiguous");
        return 1;
    }
    env->actions = PyArray_DATA(actions);
    if (PyArray_ITEMSIZE(actions) == sizeof(double)) {
        PyErr_SetString(PyExc_ValueError, "Action tensor passed as float64 (pass np.float32 buffer)");
        return 1;
    }

    PyObject *rew = PyDict_GetItemString(kwargs, "rewards");
    if (!PyObject_TypeCheck(rew, &PyArray_Type)) {
        PyErr_SetString(PyExc_TypeError, "Rewards must be a NumPy array");
        return 1;
    }
    PyArrayObject *rewards = (PyArrayObject *)rew;
    if (!PyArray_ISCONTIGUOUS(rewards)) {
        PyErr_SetString(PyExc_ValueError, "Rewards must be contiguous");
        return 1;
    }
    if (PyArray_NDIM(rewards) != 1) {
        PyErr_SetString(PyExc_ValueError, "Rewards must be 1D");
        return 1;
    }
    env->rewards = PyArray_DATA(rewards);

    PyObject *term = PyDict_GetItemString(kwargs, "terminals");
    if (!PyObject_TypeCheck(term, &PyArray_Type)) {
        PyErr_SetString(PyExc_TypeError, "Terminals must be a NumPy array");
        return 1;
    }
    PyArrayObject *terminals = (PyArrayObject *)term;
    if (!PyArray_ISCONTIGUOUS(terminals)) {
        PyErr_SetString(PyExc_ValueError, "Terminals must be contiguous");
        return 1;
    }
    if (PyArray_NDIM(terminals) != 1) {
        PyErr_SetString(PyExc_ValueError, "Terminals must be 1D");
        return 1;
    }
    env->terminals = PyArray_DATA(terminals);
    return 0;
}

static PyObject *my_shared(PyObject *self, PyObject *args, PyObject *kwargs) {
    // This function samples maps until we have enough agents to fill the batch.
    // It returns a tuple of (agent_offsets, map_ids, env_count).
    char *map_dir = unpack_str(kwargs, "map_dir");
    int num_agents = unpack(kwargs, "num_agents");
    int num_maps = unpack(kwargs, "num_maps");
    int init_mode = unpack(kwargs, "init_mode");
    int control_mode = unpack(kwargs, "control_mode");
    int sdc_controller = unpack(kwargs, "sdc_controller");
    int non_sdc_controller = unpack(kwargs, "non_sdc_controller");
    int non_vehicle_controller = unpack(kwargs, "non_vehicle_controller");
    int init_steps = unpack(kwargs, "init_steps");
    int goal_behavior = unpack(kwargs, "goal_behavior");
    float goal_target_distance = unpack(kwargs, "goal_target_distance");
    int max_controlled_agents = unpack(kwargs, "max_controlled_agents");
    int spawn_agents = 0;
    float goal_distance_min = 5.0f;
    float goal_distance_max = 50.0f;
    if (kwargs && PyDict_GetItemString(kwargs, "spawn_agents")) {
        spawn_agents = (int)unpack(kwargs, "spawn_agents");
    }
    if (kwargs && PyDict_GetItemString(kwargs, "goal_distance_min")) {
        goal_distance_min = (float)unpack(kwargs, "goal_distance_min");
    }
    if (kwargs && PyDict_GetItemString(kwargs, "goal_distance_max")) {
        goal_distance_max = (float)unpack(kwargs, "goal_distance_max");
    }

    // Deterministic map sampling
    int seed = unpack(kwargs, "seed");
    srand(seed);

    int total_agent_count = 0;
    int env_count = 0;
    int max_envs = num_agents;
    int maps_checked = 0;

    PyObject *agent_offsets = PyList_New(max_envs + 1);
    PyObject *map_ids = PyList_New(max_envs);

    // printf("map_dir: %s, num_maps: %d\n", map_dir, num_maps);

    // Getting env count
    while (total_agent_count < num_agents && env_count < max_envs) {
        char map_file[512];

        // printf("Sampling map for env %d (total agents so far: %d)\n", env_count, total_agent_count);
        //   Always sample randomly with replacement
        int map_id = rand() % num_maps;

        // printf("Sampling map_id: %d\n", map_id);

        Drive *env = calloc(1, sizeof(Drive));
        env->init_mode = init_mode;
        env->control_mode = control_mode;
        env->sdc_controller = sdc_controller;
        env->non_sdc_controller = non_sdc_controller;
        env->non_vehicle_controller = non_vehicle_controller;
        env->init_steps = init_steps;
        env->goal_behavior = goal_behavior;
        env->goal_target_distance = goal_target_distance;
        env->max_controlled_agents = max_controlled_agents;
        env->spawn_agents = spawn_agents;
        env->goal_distance_min = goal_distance_min;
        env->goal_distance_max = goal_distance_max;
        if (spawn_agents > 0) {
            env->num_agents = spawn_agents;
        }
        snprintf(map_file, sizeof(map_file), "%s/map_%03d.bin", map_dir, map_id);
        env->entities = load_map_binary(map_file, env);
        if (env->entities == NULL) {
            free(env);
            Py_DECREF(agent_offsets);
            Py_DECREF(map_ids);
            PyErr_SetString(PyExc_FileNotFoundError, map_file);
            return NULL;
        }
        if (spawn_agents > 0) {
            install_spawn_fleet(env);
        }

        // Count the number of controllable agents in map
        set_active_agents(env);
        if (spawn_agents > 0 && env->active_agent_count != spawn_agents) {
            int got = env->active_agent_count;
            for (int j = 0; j < env->num_entities; j++) {
                free_entity(&env->entities[j]);
            }
            free(env->entities);
            free(env->active_agent_indices);
            free(env->static_agent_indices);
            free(env->expert_static_agent_indices);
            free(env->tracks_to_predict_indices);
            free(env);
            Py_DECREF(agent_offsets);
            Py_DECREF(map_ids);
            char error_msg[256];
            sprintf(error_msg, "Spawned %d agents but the map produced %d", spawn_agents, got);
            PyErr_SetString(PyExc_ValueError, error_msg);
            return NULL;
        }

        // Skip map if it doesn't contain any controllable agents
        if (env->active_agent_count == 0) {
            maps_checked++;

            // Safeguard: if we've checked all available maps and found no active agents, raise an error
            if (maps_checked >= num_maps) {
                for (int j = 0; j < env->num_entities; j++) {
                    free_entity(&env->entities[j]);
                }
                free(env->entities);
                free(env->active_agent_indices);
                free(env->static_agent_indices);
                free(env->expert_static_agent_indices);
                free(env->tracks_to_predict_indices);
                free(env);
                Py_DECREF(agent_offsets);
                Py_DECREF(map_ids);
                char error_msg[256];
                sprintf(error_msg, "No controllable agents found in any of the %d available maps", num_maps);
                PyErr_SetString(PyExc_ValueError, error_msg);
                return NULL;
            }

            for (int j = 0; j < env->num_entities; j++) {
                free_entity(&env->entities[j]);
            }
            free(env->entities);
            free(env->active_agent_indices);
            free(env->static_agent_indices);
            free(env->expert_static_agent_indices);
            free(env->tracks_to_predict_indices);
            free(env);
            continue;
        }

        // Store map_id
        PyObject *map_id_obj = PyLong_FromLong(map_id);
        PyList_SetItem(map_ids, env_count, map_id_obj);
        // Store agent offset
        PyObject *offset = PyLong_FromLong(total_agent_count);
        PyList_SetItem(agent_offsets, env_count, offset);
        total_agent_count += env->active_agent_count;
        env_count++;
        for (int j = 0; j < env->num_entities; j++) {
            free_entity(&env->entities[j]);
        }
        free(env->entities);
        free(env->active_agent_indices);
        free(env->static_agent_indices);
        free(env->tracks_to_predict_indices);
        free(env->expert_static_agent_indices);
        free(env);
    }

    if (total_agent_count >= num_agents) {
        total_agent_count = num_agents;
    }

    PyObject *final_total_agent_count = PyLong_FromLong(total_agent_count);
    PyList_SetItem(agent_offsets, env_count, final_total_agent_count);
    PyObject *final_env_count = PyLong_FromLong(env_count);

    // resize lists
    PyObject *resized_agent_offsets = PyList_GetSlice(agent_offsets, 0, env_count + 1);
    PyObject *resized_map_ids = PyList_GetSlice(map_ids, 0, env_count);
    PyObject *tuple = PyTuple_New(3);
    PyTuple_SetItem(tuple, 0, resized_agent_offsets);
    PyTuple_SetItem(tuple, 1, resized_map_ids);
    PyTuple_SetItem(tuple, 2, final_env_count);
    return tuple;
}

static int my_init(Env *env, PyObject *args, PyObject *kwargs) {
    env->human_agent_idx = unpack(kwargs, "human_agent_idx");
    env->ini_file = unpack_str(kwargs, "ini_file");
    env_init_config conf = {0};
    if (ini_parse(env->ini_file, handler, &conf) < 0) {
        printf("Error while loading %s", env->ini_file);
    }
    if (kwargs && PyDict_GetItemString(kwargs, "episode_length")) {
        conf.episode_length = (int)unpack(kwargs, "episode_length");
    }
    if (conf.episode_length <= 0) {
        PyErr_SetString(PyExc_ValueError, "episode_length must be > 0 (set in INI or kwargs)");
        return -1;
    }

    // async_resets: default to 1 (training behavior), set 0 for eval
    env->async_resets = conf.async_resets;
    if (kwargs && PyDict_GetItemString(kwargs, "async_resets")) {
        env->async_resets = (int)unpack(kwargs, "async_resets");
    }
// Allow all settings to be overridden via kwargs (ini provides defaults)
#define OVERRIDE_INT(field)                                                                                            \
    if (kwargs && PyDict_GetItemString(kwargs, #field)) {                                                              \
        conf.field = (int)unpack(kwargs, #field);                                                                      \
    }
#define OVERRIDE_FLOAT(field)                                                                                          \
    if (kwargs && PyDict_GetItemString(kwargs, #field)) {                                                              \
        conf.field = (float)unpack(kwargs, #field);                                                                    \
    }

    OVERRIDE_INT(render_mode);
    OVERRIDE_INT(action_type);
    OVERRIDE_INT(dynamics_model);
    OVERRIDE_FLOAT(reward_vehicle_collision);
    OVERRIDE_FLOAT(reward_offroad_collision);
    OVERRIDE_FLOAT(obs_partner_noise_speed);
    OVERRIDE_FLOAT(obs_partner_noise_pos);
    OVERRIDE_FLOAT(reward_goal);
    OVERRIDE_INT(collision_behavior);
    OVERRIDE_INT(offroad_behavior);
    OVERRIDE_FLOAT(dt);
    OVERRIDE_INT(termination_mode);
    OVERRIDE_INT(init_mode);
    OVERRIDE_INT(control_mode);
    OVERRIDE_INT(goal_behavior);
    OVERRIDE_FLOAT(goal_target_distance);
    OVERRIDE_FLOAT(goal_radius);
    OVERRIDE_INT(max_controlled_agents);
    OVERRIDE_INT(fix_rewards);
    OVERRIDE_INT(fix_lambdas);
    OVERRIDE_FLOAT(lambda_value);
    OVERRIDE_INT(async_resets);

#undef OVERRIDE_INT
#undef OVERRIDE_FLOAT

    env->action_type = conf.action_type;
    env->dynamics_model = conf.dynamics_model;
    env->reward_vehicle_collision = conf.reward_vehicle_collision;
    env->reward_offroad_collision = conf.reward_offroad_collision;
    env->obs_partner_noise_speed = conf.obs_partner_noise_speed;
    env->obs_partner_noise_pos = conf.obs_partner_noise_pos;
    env->reward_goal = conf.reward_goal;
    env->fix_rewards = conf.fix_rewards;
    env->fix_lambdas = conf.fix_lambdas;
    env->lambda_value = conf.lambda_value;
    env->episode_length = conf.episode_length;
    env->termination_mode = conf.termination_mode;
    env->collision_behavior = conf.collision_behavior;
    env->offroad_behavior = conf.offroad_behavior;
    env->max_controlled_agents = unpack(kwargs, "max_controlled_agents");
    env->dt = conf.dt;
    env->init_mode = (int)unpack(kwargs, "init_mode");
    env->control_mode = (int)unpack(kwargs, "control_mode");
    env->sdc_controller = (int)unpack(kwargs, "sdc_controller");
    env->non_sdc_controller = (int)unpack(kwargs, "non_sdc_controller");
    env->non_vehicle_controller = (int)unpack(kwargs, "non_vehicle_controller");
    env->goal_behavior = (int)unpack(kwargs, "goal_behavior");
    env->goal_target_distance = (float)unpack(kwargs, "goal_target_distance");
    env->goal_radius = (float)unpack(kwargs, "goal_radius");
    env->render_mode = (int)unpack(kwargs, "render_mode");
    env->spawn_agents = 0;
    env->goal_distance_min = 5.0f;
    env->goal_distance_max = 50.0f;
    if (kwargs && PyDict_GetItemString(kwargs, "spawn_agents")) {
        env->spawn_agents = (int)unpack(kwargs, "spawn_agents");
    }
    if (kwargs && PyDict_GetItemString(kwargs, "goal_distance_min")) {
        env->goal_distance_min = (float)unpack(kwargs, "goal_distance_min");
    }
    if (kwargs && PyDict_GetItemString(kwargs, "goal_distance_max")) {
        env->goal_distance_max = (float)unpack(kwargs, "goal_distance_max");
    }
    env->target_speed = 0.0f;
    env->target_speed_min = 0.0f;
    env->target_speed_max = 0.0f;
    env->randomize_target_speed = 0;
    env->speed_reward_weight = 0.0f;
    env->speed_reward_sigma = 2.5f;
    env->accel_penalty = 0.0f;
    env->terminate_on_failure = 0;
    if (kwargs && PyDict_GetItemString(kwargs, "target_speed")) {
        env->target_speed = (float)unpack(kwargs, "target_speed");
    }
    if (kwargs && PyDict_GetItemString(kwargs, "target_speed_min")) {
        env->target_speed_min = (float)unpack(kwargs, "target_speed_min");
    }
    if (kwargs && PyDict_GetItemString(kwargs, "target_speed_max")) {
        env->target_speed_max = (float)unpack(kwargs, "target_speed_max");
    }
    if (kwargs && PyDict_GetItemString(kwargs, "randomize_target_speed")) {
        env->randomize_target_speed = (int)unpack(kwargs, "randomize_target_speed");
    }
    if (kwargs && PyDict_GetItemString(kwargs, "speed_reward_weight")) {
        env->speed_reward_weight = (float)unpack(kwargs, "speed_reward_weight");
    }
    if (kwargs && PyDict_GetItemString(kwargs, "speed_reward_sigma")) {
        env->speed_reward_sigma = (float)unpack(kwargs, "speed_reward_sigma");
    }
    if (kwargs && PyDict_GetItemString(kwargs, "accel_penalty")) {
        env->accel_penalty = (float)unpack(kwargs, "accel_penalty");
    }
    if (kwargs && PyDict_GetItemString(kwargs, "terminate_on_failure")) {
        env->terminate_on_failure = (int)unpack(kwargs, "terminate_on_failure");
    }
    char *map_dir = unpack_str(kwargs, "map_dir");
    int map_id = unpack(kwargs, "map_id");
    int max_agents = unpack(kwargs, "max_agents");
    int init_steps = unpack(kwargs, "init_steps");
    char map_file[512];
    snprintf(map_file, sizeof(map_file), "%s/map_%03d.bin", map_dir, map_id);
    env->num_agents = max_agents;
    env->map_name = strdup(map_file);
    env->init_steps = init_steps;
    env->timestep = init_steps;
    env->async_resets = conf.async_resets;
    init(env);
    return 0;
}

static int my_log(PyObject *dict, Log *log) {
    assign_to_dict(dict, "n", log->n);
    assign_to_dict(dict, "score", log->score);
    assign_to_dict(dict, "offroad_rate", log->offroad_rate);
    assign_to_dict(dict, "collision_rate", log->collision_rate);
    assign_to_dict(dict, "episode_length", log->episode_length);
    assign_to_dict(dict, "episode_return", log->episode_return);
    assign_to_dict(dict, "completion_rate", log->completion_rate);
    assign_to_dict(dict, "offroad_per_agent", log->offroad_per_agent);
    assign_to_dict(dict, "collisions_per_agent", log->collisions_per_agent);
    assign_to_dict(dict, "route_progress", log->route_progress);
    assign_to_dict(dict, "displacement_error_avg", log->displacement_error_avg);
    assign_to_dict(dict, "failures_per_mile", log->failures_per_mile);
    float speeding_rate = 0.0f;
    float free_flow = 1.0f;
    float safe = 0.0f;
    if (log->cruise_agents > 0.0f) {
        speeding_rate = log->speeding_rate / log->cruise_agents;
        free_flow = log->free_flow_efficiency / log->cruise_agents;
        safe = log->safe_cruising_score / log->cruise_agents;
    }
    assign_to_dict(dict, "speeding_rate", speeding_rate);
    assign_to_dict(dict, "free_flow_efficiency", free_flow);
    assign_to_dict(dict, "safe_cruising_score", safe);
    //   assign_to_dict(dict, "dnf_rate", log->dnf_rate);
    //  assign_to_dict(dict, "perc_other", log->perc_other);
    //  assign_to_dict(dict, "goals_sampled_this_episode", log->goals_sampled_this_episode);
    //  assign_to_dict(dict, "goals_reached_this_episode", log->goals_reached_this_episode);
    //  assign_to_dict(dict, "speed_at_goal", log->speed_at_goal);
    //   assign_to_dict(dict, "avg_displacement_error", log->avg_displacement_error);
    return 0;
}
