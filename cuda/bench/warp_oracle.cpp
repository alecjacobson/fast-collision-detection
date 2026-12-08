// Copyright (c) 2026. MIT License.
// CPU-only bridge to the unmodified benchmark scenes and frozen oracle.
#define main fcd_reference_main
#include "main.cpp"
#undef main
#include <memory>

namespace {
const std::vector<Scenario>& scenarios() {
    static const auto value = makeScenarios();
    return value;
}
struct Check {
    fcd::CollisionMesh mesh;
    ExactOracleResult result;
};
}

extern "C" {
int fcd_scene_count() { return static_cast<int>(scenarios().size()); }
const char* fcd_scene_name(int scene) { return scenarios().at(scene).name.c_str(); }
void fcd_scene_info(int scene, int* info, float* radius) {
    const auto& sc = scenarios().at(scene);
    info[0] = sc.restPos.size() / 3;
    info[1] = sc.faces.size() / 3;
    info[2] = sc.steps;
    info[3] = sc.evalSteps.size();
    *radius = sc.queryRadius;
}
void fcd_scene_data(int scene, float* rest, uint32_t* faces, int* eval_steps) {
    const auto& sc = scenarios().at(scene);
    std::copy(sc.restPos.begin(), sc.restPos.end(), rest);
    std::copy(sc.faces.begin(), sc.faces.end(), faces);
    std::copy(sc.evalSteps.begin(), sc.evalSteps.end(), eval_steps);
}
void fcd_scene_frame(int scene, int step, float* positions) {
    const auto frame = scenarios().at(scene).makeFrame(step);
    std::copy(frame.begin(), frame.end(), positions);
}
void* fcd_check_create(const float* rest, int vertices, const uint32_t* faces, int face_count) {
    return new Check{fcd::CollisionMesh(rest, vertices, faces, face_count), {}};
}
void fcd_check_destroy(void* handle) { delete static_cast<Check*>(handle); }
int fcd_check_edge_count(void* handle) { return static_cast<Check*>(handle)->mesh.edgeCount; }
void fcd_check_topology(void* handle, uint32_t* edges, uint32_t* adjacency) {
    const auto& mesh = static_cast<Check*>(handle)->mesh;
    std::copy(mesh.edges.begin(), mesh.edges.end(), edges);
    std::copy(mesh.vertAdj8.begin(), mesh.vertAdj8.end(), adjacency);
}
void fcd_check_evaluate(void* handle, const float* positions, float radius) {
    auto& check = *static_cast<Check*>(handle);
    std::vector<float> pos(positions, positions + 3 * check.mesh.vertexCount);
    check.result = oracle::evaluate(check.mesh, pos, radius, 4);
}
void fcd_check_score(void* handle, const uint64_t* vt, int vt_count,
                     const uint64_t* ee, int ee_count, double* scores) {
    const auto& check = *static_cast<Check*>(handle);
    const auto& result = check.result;
    const std::deque<std::unordered_set<uint64_t>> vt_window{{vt, vt + vt_count}};
    const std::deque<std::unordered_set<uint64_t>> ee_window{{ee, ee + ee_count}};
    scores[0] = windowRecall(result.vtCritGroups, vt_window);
    scores[1] = windowRecall(result.eeCritGroups, ee_window);
    scores[2] = windowRecall(result.vtTopKGroups, vt_window);
    scores[3] = windowRecall(result.eeTopKGroups, ee_window);
    scores[4] = result.vtAllCount + result.eeAllCount;
}
}
