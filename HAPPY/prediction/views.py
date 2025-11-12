from django.shortcuts import render

def happy(request):
    import pandas as pd
    path= r"C:\Users\Asus\OneDrive\Desktop\project\HAPPY\happydata.csv"
    data=pd.read_csv(path)
    result = None

    i = data[['infoavail', 'housecost', 'policetrust', 'Events']]
    o = data['happy']

    if request.method == 'POST':
        ia = float(request.POST['infoavail'])
        hc = float(request.POST['housecost'])
        pt = float(request.POST['policetrust'])
        e = float(request.POST['Events'])

        import sklearn
        from sklearn.model_selection import train_test_split
        x_train, x_test, y_train, y_test = train_test_split(i, o, train_size=0.8)

        from sklearn.ensemble import RandomForestClassifier
        model = RandomForestClassifier(n_estimators=200)
        model.fit(x_train, y_train)

        result = model.predict([[ia, hc, pt, e]])

    return render(request, 'project.html', {'Result': result})
