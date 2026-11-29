#version 450

layout(set = 0, binding = 0, std140) uniform SceneData {
    mat4 view;
    mat4 proj;
    vec4 cameraPos;
    vec4 ambient;
    vec4 dirDirection;
    vec4 dirColor;
    ivec4 counts;
    // --- Тени (лаба 4) ---
    mat4 sunViewProj;   // ортографическая проекция * lookAt солнца
    mat4 spotViewProj;  // перспективная проекция * lookAt прожектора с тенью
    vec4 shadowParams;  // x - bias солнца, y - bias прожектора, z/w - тень солнца/прожектора включена
    ivec4 shadowSpot;   // x - индекс прожектора с тенью (-1 - нет)
} scene;

layout(set = 1, binding = 0, std140) uniform ModelData {
    mat4 model;
    mat4 normalMatrix;
    vec4 albedo;
    vec4 specular;
    vec4 uvScale;
    vec4 extra;
} modelData;

layout(location = 0) in vec3 inPosition;

void main() {
    gl_Position = scene.proj * scene.view * modelData.model * vec4(inPosition, 1.0);
}
