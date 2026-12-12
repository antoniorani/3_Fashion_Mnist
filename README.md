# Fashion AI Lab

Práctica interactiva del Curso de Inteligencia Artificial y Estadística de Datos. Aprende a clasificar imágenes con una red neuronal entrenada realmente en tu navegador.

## Publicación

En Settings → Pages, selecciona **Deploy from a branch**, rama `main`, carpeta `/ (root)`, y pulsa Save. La URL prevista es https://antoniorani.github.io/3_Fashion_Mnist/ .

## Uso docente

Abre la web en un navegador actualizado (Chrome, Edge, Firefox o Safari). Requiere conexión para cargar TensorFlow.js y los datos oficiales. No requiere cuenta, backend ni instalación. Los pesos se entrenan localmente y se conservan durante la sesión.

Recorrido: explorar datos, entender píxeles y normalización, configurar la red, entrenar y evaluar con imágenes de prueba independientes. Cambia una variable cada vez y compara los intentos.

El modo rápido utiliza 5.000 ejemplos de entrenamiento y 1.000 de validación, con dos capas de 64 y 32 neuronas y 8 épocas. El preset original recupera 55.000/5.000, 300/300 neuronas, ReLU, Softmax, SGD (0,01), lotes de 32 y 30 épocas. Es más exigente y puede tardar bastante. Las muestras reducidas proceden de los conjuntos originales, con orden reproducible y sin solapamiento. La evaluación usa las 10.000 imágenes oficiales de test. La pérdida categórica con etiquetas one-hot es equivalente a la sparse categorical crossentropy del notebook.

## Desarrollo

Sitio estático sin proceso de compilación. Para pruebas locales: `python -m http.server 8000` y abre `http://localhost:8000`. El navegador necesita acceso a jsDelivr y a los archivos gzip oficiales de Fashion-MNIST (aprox. 30 MB). No hay métricas simuladas ni modelos preentrenados. Utiliza un navegador con soporte de DecompressionStream (gzip). Se recomienda comprobar la carga y completar una prueba de entrenamiento antes de clase, especialmente si la red corporativa bloquea CDN o GitHub Raw.

## Fuentes

- [Fashion-MNIST, Zalando Research (MIT)](https://github.com/zalandoresearch/fashion-mnist)
- [TensorFlow.js](https://www.tensorflow.org/js)
- Notebook original del curso: `3_Fashion_Mnist.ipynb` (material docente de referencia, no incluido en este repositorio).
