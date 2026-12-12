# Fashion AI Lab

Autor: Antonio Ramos Nieto.

Práctica interactiva del Curso de Inteligencia Artificial y Estadística de Datos. Aprende a clasificar imágenes con una red neuronal entrenada realmente en tu navegador.

## Publicación

En Settings → Pages, selecciona **Deploy from a branch**, rama `main`, carpeta `/ (root)`, y pulsa Save. La URL prevista es https://antoniorani.github.io/3_Fashion_Mnist/ .

## Uso docente

Abre la web en un navegador actualizado (Chrome, Edge, Firefox o Safari). Requiere conexión para cargar TensorFlow.js y los datos oficiales. No requiere cuenta, backend ni instalación. Los pesos se entrenan localmente y se conservan durante la sesión.

Recorrido: explorar datos, entender píxeles y normalización, configurar la red, entrenar y evaluar con imágenes de prueba independientes. Cambia una variable cada vez y compara los intentos.

En el paso 2 se selecciona la cantidad de datos (por defecto, 5.000 ejemplos de entrenamiento y 1.000 de validación). El paso 3 comienza con dos capas ocultas sin neuronas ni activaciones preseleccionadas, y 8 épocas. Se pueden configurar de 1 a 5 capas ocultas. El alumno elige el número de neuronas y la activación de cada capa, incluida la salida, que debe tener 10 neuronas y usar Softmax. Los campos pendientes o incorrectos impiden avanzar al entrenamiento. Por decisión didáctica, Softmax se reserva para la salida (no se considera matemáticamente inválida en otros contextos). Se admiten de 1 a 15 épocas. El optimizador SGD, la tasa de aprendizaje 0,01, el tamaño de lote 64 y la entropía cruzada categórica quedan fijos. Las muestras reducidas proceden de los conjuntos originales, con orden reproducible y sin solapamiento. La evaluación usa las 10.000 imágenes oficiales de test.

## Desarrollo

Sitio estático sin proceso de compilación. Para pruebas locales: `python -m http.server 8000` y abre `http://localhost:8000`. El navegador necesita acceso a jsDelivr y a los archivos gzip oficiales de Fashion-MNIST (aprox. 30 MB). No hay métricas simuladas ni modelos preentrenados. Utiliza un navegador con soporte de DecompressionStream (gzip). Se recomienda comprobar la carga y completar una prueba de entrenamiento antes de clase, especialmente si la red corporativa bloquea CDN o GitHub Raw.

## Fuentes

- [Fashion-MNIST, Zalando Research (MIT)](https://github.com/zalandoresearch/fashion-mnist)
- [TensorFlow.js](https://www.tensorflow.org/js)
- Notebook original del curso: `3_Fashion_Mnist.ipynb` (material docente de referencia, no incluido en este repositorio).
