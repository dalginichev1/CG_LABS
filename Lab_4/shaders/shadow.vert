#version 450

// Проход карты теней: единственный вершинный шейдер, который просто
// проецирует геометрию в пространство источника света.
// Фрагментного шейдера нет - записывается только глубина.

layout(set = 0, binding = 0, std140) uniform SceneData {
    mat4 view;
    mat4 proj;
    vec4 cameraPos;
    vec4 ambient;
    vec4 dirDirection;
    vec4 dirColor;
    ivec4 counts;
    mat4 sunViewProj;
    mat4 spotViewProj;
    vec4 shadowParams;
    ivec4 shadowSpot;
} scene;

layout(set = 1, binding = 0, std140) uniform ModelData {
    mat4 model;
    mat4 normalMatrix;
    vec4 albedo;
    vec4 specular;
    vec4 uvScale;
    vec4 extra;
} modelData;

// 0 - солнце (ортографическая проекция), 1 - прожектор (перспективная)
layout(push_constant) uniform PushConstants {
    uint lightIndex;
} pc;

layout(location = 0) in vec3 inPosition;

void main() {
    mat4 lightViewProj = (pc.lightIndex == 0u) ? scene.sunViewProj : scene.spotViewProj;
    gl_Position = lightViewProj * modelData.model * vec4(inPosition, 1.0);
}
