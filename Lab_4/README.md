# Лабораторная работа №4: Наложение теней

Построена на коде лабы 3 (текстуры, освещение, камера).

    source/     main.cpp, application.*, graphics_internal.*
    shaders/    shader.vert/frag, unlit.vert/frag, shadow.vert (проход карты теней)
    textures/   текстуры (как в лабе 3)
    tools/      generate_textures.cpp

## Запуск

1. Запустить `compile_shaders.bat` (или `.sh`): появился новый шейдер `shadow.vert`,
   изменились остальные - старые `*.spv` нужно перезаписать.
2. Собрать проект через CMake, запускать из каталога проекта.
3. Нужна видеокарта и драйвер с Vulkan 1.3 (динамический рендеринг).

## Что изменилось по сравнению с лабой 3

- `graphics_internal.cpp`: Vulkan 1.3, включена фича `dynamicRendering`.
- Две карты теней 2048x2048 (D32_SFLOAT): солнце (ортографическая проекция)
  и один прожектор (перспективная проекция, доп. задание).
- Карты рисуются каждый кадр через `vkCmdBeginRendering` (без VkRenderPass и VkFramebuffer)
  конвейером `shadowPipeline` с единственным вершинным шейдером `shadow.vert`.
- Сэмплер со сравнением глубины (`compareOp = LESS`), в шейдере `sampler2DShadow`.
- В ImGui раздел «Тени»: площадь покрытия, расстояние до солнца, сдвиг глубины
  (bias и slope bias); у прожектора флажок «Отбрасывает тень».
