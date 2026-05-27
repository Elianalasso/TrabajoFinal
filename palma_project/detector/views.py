from django.shortcuts import render
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import os
from django.core.files.storage import FileSystemStorage

model = load_model('modelo_ml.h5')

def index(request):

    resultado = None
    confianza = None
    imagen_url = None

    if request.method == 'POST' and request.FILES['imagen']:

        imagen = request.FILES['imagen']

        fs = FileSystemStorage()

        filename = fs.save(imagen.name, imagen)

        imagen_url = fs.url(filename)

        ruta = fs.path(filename)

        img = image.load_img(ruta, target_size=(224,224))
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = img_array / 255.0

        pred = model.predict(img_array)

        valor = pred[0][0]

        if valor > 0.5:
            resultado = "Palma Sana"
            confianza = round(valor * 100,2)
        else:
            resultado = "Palma con Marchitez Letal"
            confianza = round((1-valor)*100,2)

    return render(request,'index.html',{
        'resultado':resultado,
        'confianza':confianza,
        'imagen_url':imagen_url
    })