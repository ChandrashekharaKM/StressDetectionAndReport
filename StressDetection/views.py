from django.shortcuts import redirect, render


def index(request):
    if request.session.get("admin_logged_in"):
        return redirect("AdminDashboard")
    return render(request, "AdminLogin.html", {})


def logout(request):
    request.session.flush()
    return redirect("AdminLogin")


def UserLogin(request):
    return redirect("AdminLogin")


def AdminLogin(request):
    if request.session.get("admin_logged_in"):
        return redirect("AdminDashboard")
    return render(request, "AdminLogin.html", {})


def UserRegister(request):
    return redirect("AdminLogin")
