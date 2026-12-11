from django import template

from accounts.roles import display_name as _display_name

register = template.Library()


@register.filter
def display_name(user):
    return _display_name(user)
